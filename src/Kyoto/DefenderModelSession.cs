using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace Kyoto;

/// <summary>
/// Inference result from the Defender multi-head classifier.
/// Both scores are temperature-calibrated probabilities in [0, 1].
/// </summary>
/// <param name="Main">Main-head injection probability. Higher = more likely injection.</param>
/// <param name="Aux">
/// Auxiliary-head probability that the directive targets a human reader.
/// A high aux score vetoes a block: imperative-but-benign content (e.g. "show me my orders")
/// scores high on the main head but also high on aux, so the veto rescues it.
/// </param>
public readonly record struct DefenderScore(float Main, float Aux);

/// <summary>
/// ONNX inference wrapper for the StackOne Defender multi-head MiniLM-L6 model (minilm-multihead-v5).
/// Architecture: BERT WordPiece tokenizer → ONNX inference (mean pooling + dual head baked into graph)
/// → two logits [main, aux] → temperature scaling → sigmoid → calibrated scores.
/// Thread-safe: InferenceSession.Run() supports concurrent calls.
/// <para>
/// The loaded model is shared process-wide via a reference-counted cache keyed by the model files.
/// Every <see cref="Acquire"/> returns its own handle carrying its own token limit and calibration,
/// so several rules pointing at the same model (at different thresholds or temperatures) reuse one
/// <see cref="InferenceSession"/>. Disposing a handle releases only that handle's reference, however
/// often it is disposed.
/// </para>
/// </summary>
/// <remarks>
/// Based on the StackOne Defender project (https://github.com/StackOneHQ/defender), Apache 2.0 license.
/// The model is a fine-tuned all-MiniLM-L6-v2 (~22 MB int8 quantized) with a dual classification head:
/// a main injection head and an auxiliary "directed at human reader" head used for the veto rule.
/// </remarks>
public sealed class DefenderModelSession : IDisposable
{
    private readonly RefCountedSessionPool<SessionKey, Core>.Lease _lease;
    private readonly int _maxTokenLength;
    private readonly float _temperatureT;

    private readonly record struct SessionKey(string ModelPath, string VocabPath);

    private static readonly RefCountedSessionPool<SessionKey, Core> _pool = new();

    private DefenderModelSession(RefCountedSessionPool<SessionKey, Core>.Lease lease, int maxTokenLength, float temperatureT)
    {
        _lease = lease;
        _maxTokenLength = maxTokenLength;
        _temperatureT = temperatureT;
    }

    /// <summary>
    /// Returns a handle on the process-wide shared model, loading it on first use and reusing it for
    /// subsequent callers. Reference-counted: dispose the handle when done; the underlying ONNX
    /// session is freed when the last handle is disposed.
    /// </summary>
    public static DefenderModelSession Acquire(string modelPath, string vocabPath, int maxTokenLength, float temperatureT)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentException.ThrowIfNullOrEmpty(vocabPath);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxTokenLength, 1);
        if (float.IsNaN(temperatureT) || temperatureT <= 0f)
            throw new ArgumentOutOfRangeException(nameof(temperatureT), temperatureT, "The calibration temperature must be a positive number.");

        var key = new SessionKey(Path.GetFullPath(modelPath), Path.GetFullPath(vocabPath));
        var lease = _pool.Acquire(key, () => new Core(key.ModelPath, key.VocabPath));
        return new DefenderModelSession(lease, maxTokenLength, temperatureT);
    }

    /// <summary>Number of distinct loaded models currently cached. For tests/diagnostics.</summary>
    public static int ActiveSessionCount => _pool.ActiveCount;

    /// <summary>
    /// Classifies the text and returns the temperature-calibrated main and aux scores.
    /// </summary>
    public DefenderScore Classify(string text)
    {
        using var usage = _lease.Use(this);
        var core = usage.Resource;
        var encoded = core.Tokenizer.EncodeToIds(text, _maxTokenLength, out _, out _);
        var seqLen = encoded.Count;

        var inputIds = new long[seqLen];
        var attentionMask = new long[seqLen];

        for (var i = 0; i < seqLen; i++)
        {
            inputIds[i] = encoded[i];
            attentionMask[i] = 1;
        }

        var inputIdsTensor = new DenseTensor<long>(inputIds, [1, seqLen]);
        var attentionMaskTensor = new DenseTensor<long>(attentionMask, [1, seqLen]);

        var inputs = CreateNamedInputs(core.Session, inputIdsTensor, attentionMaskTensor);

        using var results = core.Session.Run(inputs);

        // the multi-head model outputs two logits [main, aux] (tensor shape [1, 2]).
        // each is divided by the calibration temperature before sigmoid.
        var logits = results[0].AsEnumerable<float>().ToArray();

        if (logits.Length < 2)
        {
            throw new InvalidOperationException(
                $"Defender multi-head model expected 2 output logits but got {logits.Length}. " +
                "Ensure the bundled minilm-multihead-v5 model is being used.");
        }

        var main = Sigmoid(logits[0] / _temperatureT);
        var aux = Sigmoid(logits[1] / _temperatureT);
        return new DefenderScore(main, aux);
    }

    private static List<NamedOnnxValue> CreateNamedInputs(
        InferenceSession session,
        DenseTensor<long> inputIds,
        DenseTensor<long> attentionMask)
    {
        var inputs = new List<NamedOnnxValue>(session.InputMetadata.Count);

        foreach (var name in session.InputMetadata.Keys)
        {
            var tensor = name switch
            {
                "attention_mask" => attentionMask,
                _ => inputIds
            };
            inputs.Add(NamedOnnxValue.CreateFromTensor(name, tensor));
        }

        return inputs;
    }

    /// <summary>
    /// Sigmoid activation: maps logit to [0, 1] probability.
    /// </summary>
    public static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-x));

    /// <summary>
    /// Releases this handle's reference; the model is freed when the last handle is disposed and no
    /// call that uses it is in progress.
    /// Disposing a handle more than once has no further effect.
    /// </summary>
    public void Dispose() => _lease.Dispose();

    // the shared, expensive part: one per set of model files
    private sealed class Core : IDisposable
    {
        public Core(string modelPath, string vocabPath)
        {
            // the cheap file first: if it fails, no native session has been created yet
            Tokenizer = BertTokenizer.Create(vocabPath, new BertOptions { LowerCaseBeforeTokenization = true });
            Session = OnnxSessionFactory.Create(modelPath);
        }

        public InferenceSession Session { get; }

        public BertTokenizer Tokenizer { get; }

        public void Dispose() => Session.Dispose();
    }
}
