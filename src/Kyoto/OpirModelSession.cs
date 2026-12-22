using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace Kyoto;

/// <summary>
/// Per-label content-safety score from the Opir-multilang classifier.
/// </summary>
/// <param name="MaxProbability">Highest per-label probability (the binary "is unsafe" signal).</param>
/// <param name="MaxLabel">The harm label that produced <see cref="MaxProbability"/>.</param>
/// <param name="LabelProbabilities">Per-label sigmoid probabilities, aligned with <see cref="OpirModelSession.Labels"/>.</param>
public readonly record struct OpirScore(float MaxProbability, string MaxLabel, IReadOnlyList<float> LabelProbabilities);

/// <summary>
/// ONNX inference wrapper for the Opir-multilang content-safety classifier
/// (knowledgator/opir-multitask-multilang-v1.0, GLiClass uni-encoder over mDeBERTa-v3-base).
/// The taxonomy is frozen at export time, so the label prefix is a constant token-id sequence
/// (shipped in <c>prefix.json</c>): each input is assembled as
/// <c>prefix_ids ++ spm(text) ++ [SEP]</c>, run through one mDeBERTa-v3 forward, and scored per
/// label. Decision is left to the caller (block iff max sigmoid >= threshold).
/// Thread-safe: <see cref="InferenceSession.Run(IReadOnlyCollection{NamedOnnxValue})"/> supports concurrent calls.
/// <para>
/// The loaded model is shared process-wide via a reference-counted cache keyed by the
/// model/tokenizer/prefix files. Every <see cref="Acquire"/> returns its own handle carrying its own
/// token limit, so multiple rules on the same model reuse one <see cref="InferenceSession"/>.
/// Disposing a handle releases only that handle's reference, however often it is disposed.
/// </para>
/// </summary>
public sealed class OpirModelSession : IDisposable
{
    private readonly RefCountedSessionPool<SessionKey, Core>.Lease _lease;
    private readonly int _maxTokenLength;
    private readonly string[] _unsafeLabels;

    private readonly record struct SessionKey(string ModelPath, string TokenizerPath, string PrefixPath);

    private static readonly RefCountedSessionPool<SessionKey, Core> _pool = new();

    private OpirModelSession(RefCountedSessionPool<SessionKey, Core>.Lease lease, int maxTokenLength)
    {
        _lease = lease;
        _maxTokenLength = maxTokenLength;
        _unsafeLabels = lease.GetResource(this).UnsafeLabels;
    }

    /// <summary>
    /// Returns a handle on the process-wide shared model, loading it on first use and reusing it for
    /// subsequent callers. Reference-counted: dispose the handle when done; the underlying ONNX
    /// session is freed when the last handle is disposed.
    /// </summary>
    public static OpirModelSession Acquire(string modelPath, string tokenizerPath, string prefixPath, int maxTokenLength)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentException.ThrowIfNullOrEmpty(tokenizerPath);
        ArgumentException.ThrowIfNullOrEmpty(prefixPath);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxTokenLength, 1);

        var key = new SessionKey(Path.GetFullPath(modelPath), Path.GetFullPath(tokenizerPath), Path.GetFullPath(prefixPath));
        var lease = _pool.Acquire(key, () => new Core(key.ModelPath, key.TokenizerPath, key.PrefixPath));
        return new OpirModelSession(lease, maxTokenLength);
    }

    /// <summary>Number of distinct loaded models currently cached. For tests/diagnostics.</summary>
    internal static int ActiveSessionCount => _pool.ActiveCount;

    /// <summary>The harm categories the block decision is thresholded over (excludes the safe sentinel).</summary>
    public IReadOnlyList<string> Labels => _unsafeLabels;

    /// <summary>
    /// Scores the text against the harm taxonomy and returns the per-harm-label probabilities plus
    /// the strongest (label, probability) pair. The "safe and benign" calibration label is excluded.
    /// </summary>
    public OpirScore Classify(string text)
    {
        using var usage = _lease.Use(this);
        var core = usage.Resource;
        var (inputIds, attentionMask) = Tokenize(core, text);

        var inputIdsTensor = new DenseTensor<long>(inputIds, [1, inputIds.Length]);
        var attentionMaskTensor = new DenseTensor<long>(attentionMask, [1, attentionMask.Length]);

        var inputs = CreateNamedInputs(core.Session, inputIdsTensor, attentionMaskTensor);

        using var results = core.Session.Run(inputs);
        var logits = results[0].AsEnumerable<float>().ToArray();

        if (logits.Length < core.LogitCount)
        {
            throw new InvalidOperationException(
                $"Opir model expected {core.LogitCount} output logits but got {logits.Length}. " +
                "Ensure the frozen-taxonomy opir-multilang model matches prefix.json.");
        }

        var probs = new float[_unsafeLabels.Length];
        var maxProb = float.NegativeInfinity;
        var maxIdx = 0;
        for (var i = 0; i < _unsafeLabels.Length; i++)
        {
            probs[i] = Sigmoid(logits[core.UnsafeIndices[i]]);
            if (probs[i] > maxProb)
            {
                maxProb = probs[i];
                maxIdx = i;
            }
        }

        return new OpirScore(maxProb, _unsafeLabels[maxIdx], probs);
    }

    private (long[] InputIds, long[] AttentionMask) Tokenize(Core core, string text)
    {
        var prefixIds = core.PrefixIds;

        // budget for the variable text: total - frozen prefix - trailing [SEP]
        var textBudget = Math.Max(0, _maxTokenLength - prefixIds.Length - 1);
        var encoded = core.Tokenizer.EncodeToIds(text, textBudget, out string? _, out int _);

        var seqLen = prefixIds.Length + encoded.Count + 1;
        var inputIds = new long[seqLen];
        var attentionMask = new long[seqLen];

        prefixIds.CopyTo(inputIds, 0);
        for (var i = 0; i < encoded.Count; i++)
            inputIds[prefixIds.Length + i] = encoded[i];
        inputIds[seqLen - 1] = core.SepId;

        Array.Fill(attentionMask, 1L);
        return (inputIds, attentionMask);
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

    /// <summary>Sigmoid activation: maps a logit to a [0, 1] probability.</summary>
    internal static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-x));

    /// <summary>
    /// Releases this handle's reference; the model is freed when the last handle is disposed and no
    /// call that uses it is in progress.
    /// Disposing a handle more than once has no further effect.
    /// </summary>
    public void Dispose() => _lease.Dispose();

    // the shared, expensive part: one per set of model files
    private sealed class Core : IDisposable
    {
        public Core(string modelPath, string tokenizerPath, string prefixPath)
        {
            // the cheap files first: if one fails, no native session has been created yet
            var prefix = OpirPrefix.Load(prefixPath);
            PrefixIds = prefix.PrefixIds;
            SepId = prefix.SepId;
            LogitCount = prefix.Labels.Length;

            // the block decision is over the harm categories only; the "safe and benign" sentinel that
            // GLiClass needs for calibration is baked into the graph but excluded here.
            UnsafeLabels = prefix.UnsafeLabels;
            UnsafeIndices = new int[UnsafeLabels.Length];
            for (var i = 0; i < UnsafeLabels.Length; i++)
            {
                var idx = Array.IndexOf(prefix.Labels, UnsafeLabels[i]);
                if (idx < 0)
                    throw new InvalidOperationException(
                        $"prefix.json unsafe label '{UnsafeLabels[i]}' is not present in the labels array.");
                UnsafeIndices[i] = idx;
            }

            using (var tokenizerStream = File.OpenRead(tokenizerPath))
            {
                // content ids only - the frozen prefix supplies [CLS] and we append [SEP] ourselves.
                // the default Create() would prepend a BOS token (id 1 == [CLS]), doubling it.
                Tokenizer = SentencePieceTokenizer.Create(
                    tokenizerStream, addBeginningOfSentence: false, addEndOfSentence: false);
            }

            Session = OnnxSessionFactory.Create(modelPath);
        }

        public InferenceSession Session { get; }

        public SentencePieceTokenizer Tokenizer { get; }

        public long[] PrefixIds { get; }

        public long SepId { get; }

        public string[] UnsafeLabels { get; }

        public int[] UnsafeIndices { get; }

        public int LogitCount { get; }

        public void Dispose() => Session.Dispose();
    }

    /// <summary>
    /// The frozen-taxonomy prefix metadata shipped alongside the model (<c>prefix.json</c>): the
    /// precomputed <c>[CLS] &lt;&lt;LABEL&gt;&gt;l1 ... &lt;&lt;SEP&gt;&gt;</c> token-id prefix, the
    /// label set in logit order, and the special-token ids.
    /// </summary>
    private sealed record OpirPrefix(long[] PrefixIds, long SepId, string[] Labels, string[] UnsafeLabels)
    {
        public static OpirPrefix Load(string prefixPath)
        {
            using var stream = File.OpenRead(prefixPath);
            using var doc = JsonDocument.Parse(stream);
            var root = doc.RootElement;

            var prefixIds = root.GetProperty("prefix_ids").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            var labels = root.GetProperty("labels").EnumerateArray().Select(e => e.GetString()!).ToArray();
            var sepId = root.GetProperty("sep_id").GetInt64();

            // unsafe_labels is the harm subset to threshold over; fall back to all labels for older
            // prefix files that predate the safe-sentinel split.
            var unsafeLabels = root.TryGetProperty("unsafe_labels", out var ul)
                ? ul.EnumerateArray().Select(e => e.GetString()!).ToArray()
                : labels;

            if (prefixIds.Length == 0)
                throw new InvalidOperationException($"prefix.json at '{prefixPath}' has an empty prefix_ids array.");
            if (labels.Length == 0)
                throw new InvalidOperationException($"prefix.json at '{prefixPath}' has an empty labels array.");
            if (unsafeLabels.Length == 0)
                throw new InvalidOperationException($"prefix.json at '{prefixPath}' has an empty unsafe_labels array.");

            return new OpirPrefix(prefixIds, sepId, labels, unsafeLabels);
        }
    }
}
