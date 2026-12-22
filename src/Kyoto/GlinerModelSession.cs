using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace Kyoto;

/// <summary>A named-entity span over the original text: char offsets, model label, and sigmoid score.</summary>
/// <param name="CharStart">Start offset (inclusive) in the original text.</param>
/// <param name="CharEnd">End offset (exclusive) in the original text.</param>
/// <param name="Label">The model prompt label (lowercase, e.g. <c>person</c>).</param>
/// <param name="Score">Sigmoid probability in [0, 1].</param>
public readonly record struct NerSpan(int CharStart, int CharEnd, string Label, float Score);

/// <summary>
/// ONNX inference wrapper for a zero-shot GLiNER-style span NER model (mDeBERTa-v3 backbone).
/// Unlike the frozen-taxonomy content-safety classifier, the entity labels are part of the runtime
/// input: each call assembles
/// <c>[CLS] (&lt;&lt;ENT&gt;&gt; label-subwords)xN &lt;&lt;SEP&gt;&gt; word-subwords... [SEP]</c>, with a
/// <c>words_mask</c> marking the first subword of each text word, enumerates every word span up to
/// <c>max_width</c>, scores each against every label, and decodes via sigmoid -> threshold -> greedy
/// selection. Span word indices are mapped back to character offsets.
/// Thread-safe: <see cref="InferenceSession.Run(IReadOnlyCollection{NamedOnnxValue})"/> supports concurrent calls.
/// <para>
/// A text too long for one forward pass is analyzed in overlapping windows. Each span is decided by
/// the window in which it has the most context on both sides, so an entity lying across a window
/// boundary is still seen whole and reported once.
/// </para>
/// <para>
/// The loaded model is shared process-wide via a reference-counted cache keyed by the
/// model/tokenizer/config files. Every <see cref="Acquire"/> returns its own handle carrying its own
/// length and width caps, so multiple recognizers on the same model reuse one
/// <see cref="InferenceSession"/> whatever their caps are. Disposing a handle releases only that
/// handle's reference, however often it is disposed. A prediction in progress keeps the model loaded
/// until it is done, so a handle may be disposed while another thread is using it.
/// </para>
/// </summary>
public sealed class GlinerModelSession : IDisposable
{
    // A "word" with more tokens than this is not a word of any language but an unbroken blob (an id,
    // an encoded payload). Scored as one word it would crowd everything else out of its window, and
    // anything glued to it would never be looked at, so it is taken apart (see SplitLongWord).
    private const int MaxWordTokens = 128;

    // an over-long word that has no hyphen or underscore to split at is cut into pieces this long
    private const int LongWordPieceCodePoints = 48;

    private readonly RefCountedSessionPool<SessionKey, Core>.Lease _lease;
    private readonly int _maxTokenLength;
    private readonly int _maxSpanWidth;
    private readonly int _maxChunkChars;

    private readonly record struct SessionKey(string ModelPath, string TokenizerPath, string ConfigPath);

    private static readonly RefCountedSessionPool<SessionKey, Core> _pool = new();

    private GlinerModelSession(RefCountedSessionPool<SessionKey, Core>.Lease lease, int maxTokenLength, int maxSpanWidth, int maxChunkChars)
    {
        _lease = lease;
        _maxTokenLength = maxTokenLength;
        _maxSpanWidth = maxSpanWidth;
        _maxChunkChars = maxChunkChars;
    }

    /// <summary>
    /// Returns a handle on the process-wide shared model, loading it on first use. Reference counted:
    /// dispose the handle when done; the model is freed when the last handle is disposed.
    /// </summary>
    /// <param name="modelPath">Path to the ONNX model.</param>
    /// <param name="tokenizerPath">Path to the SentencePiece model (<c>spm.model</c>).</param>
    /// <param name="configPath">Path to <c>config.json</c> (special-token ids and the export's span width).</param>
    /// <param name="maxTokenLength">Maximum length, in tokens, of one forward pass (labels included).</param>
    /// <param name="maxSpanWidth">
    /// Widest span, in words, that is reported. Values above the width the model was exported with have
    /// no effect; smaller values only narrow what is reported.
    /// </param>
    /// <param name="maxChunkChars">Maximum number of word characters in one forward pass.</param>
    public static GlinerModelSession Acquire(string modelPath, string tokenizerPath, string configPath, int maxTokenLength, int maxSpanWidth, int maxChunkChars)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentException.ThrowIfNullOrEmpty(tokenizerPath);
        ArgumentException.ThrowIfNullOrEmpty(configPath);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxTokenLength, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxSpanWidth, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxChunkChars, 1);

        var key = new SessionKey(Path.GetFullPath(modelPath), Path.GetFullPath(tokenizerPath), Path.GetFullPath(configPath));
        var lease = _pool.Acquire(key, () => new Core(key.ModelPath, key.TokenizerPath, key.ConfigPath));
        return new GlinerModelSession(lease, maxTokenLength, maxSpanWidth, maxChunkChars);
    }

    /// <summary>Number of distinct loaded models currently cached. For tests/diagnostics.</summary>
    internal static int ActiveSessionCount => _pool.ActiveCount;

    /// <summary>The widest span (number of words) this handle reports. Exposed for diagnostics.</summary>
    internal int MaxSpanWidth => Math.Min(_maxSpanWidth, _lease.GetResource(this).Config.MaxWidth);

    /// <summary>
    /// Detects entity spans for the given labels and returns those scoring at or above
    /// <paramref name="threshold"/>, decoded flat (no overlaps), mapped to character offsets.
    /// </summary>
    public IReadOnlyList<NerSpan> Predict(string text, IReadOnlyList<string> labels, float threshold) =>
        Predict(text, labels, threshold, flatNer: true, CancellationToken.None);

    /// <summary>
    /// Detects entity spans for the given labels and returns those scoring at or above
    /// <paramref name="threshold"/>, mapped to character offsets and ordered by position.
    /// </summary>
    /// <param name="text">The text to analyze.</param>
    /// <param name="labels">The entity labels to look for (e.g. <c>person</c>).</param>
    /// <param name="threshold">Minimum sigmoid score of a reported span.</param>
    /// <param name="flatNer">
    /// <see langword="true"/> for flat output: the highest-scoring span wins and anything overlapping
    /// it is dropped. <see langword="false"/> additionally keeps spans nested inside, or containing,
    /// an accepted one (gliner's <c>flat_ner=False</c>); only spans that partially cross an accepted
    /// span, or repeat its exact range, are dropped. Use it when the caller wants everything the model
    /// is confident about - a redactor covering the union of the spans, for instance - and resolves
    /// the overlaps itself.
    /// </param>
    /// <param name="cancellationToken">Observed between forward passes.</param>
    /// <exception cref="ObjectDisposedException">This handle has been disposed, or the process is shutting down.</exception>
    public IReadOnlyList<NerSpan> Predict(string text, IReadOnlyList<string> labels, float threshold, bool flatNer, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(labels);
        if (float.IsNaN(threshold))
            throw new ArgumentOutOfRangeException(nameof(threshold), "The threshold must be a number.");

        using var usage = _lease.Use(this);
        var core = usage.Resource;
        if (string.IsNullOrEmpty(text) || labels.Count == 0)
            return [];

        // encode the (stable) labels once and compute the exact prompt token cost:
        // [CLS] + sum over labels(<<ENT>> + label-subwords) + <<SEP>>. labelSubwords feeds both the
        // window budget and the per-window input assembly, so labels are never re-tokenized.
        var labelSubwords = new long[labels.Count][];
        var promptTokens = 2; // [CLS] and the trailing <<SEP>> that closes the prompt
        for (var i = 0; i < labels.Count; i++)
        {
            labelSubwords[i] = EncodeWord(core, labels[i]);
            promptTokens += 1 + labelSubwords[i].Length; // <<ENT>> + the label's subwords
        }

        // reserve the prompt prefix and the trailing [SEP]; the rest is the per-window word budget.
        var tokenBudget = Math.Max(8, _maxTokenLength - promptTokens - 1);

        var words = SplitWords(core, text, Math.Min(tokenBudget, MaxWordTokens));
        if (words.Length == 0)
            return [];

        var widthLimit = Math.Min(_maxSpanWidth, core.Config.MaxWidth);
        var windows = PlanWindows(words, tokenBudget, _maxChunkChars, widthLimit);

        var decoded = new List<WindowSpan>();
        var candidates = new List<SpanCandidate>();
        for (var w = 0; w < windows.Count; w++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            usage.ThrowIfShuttingDown(this);

            candidates.Clear();
            ScoreWindow(core, words, windows[w], labels, labelSubwords, threshold, widthLimit, candidates);
            CollectWindowSpans(GreedyDecode(candidates, flatNer), windows, w, decoded);
        }

        var selected = MergeWindows(decoded, words.Length, flatNer);

        var spans = new List<NerSpan>(selected.Count);
        foreach (var c in selected)
            spans.Add(new NerSpan(c.CharStart, c.CharEnd, c.Label, c.Score));

        return spans;
    }

    // runs one forward pass over the window and adds its above-threshold candidates, with word
    // indices relative to the whole text
    private static void ScoreWindow(
        Core core, Word[] allWords, Window window, IReadOnlyList<string> labels, long[][] labelSubwords,
        float threshold, int widthLimit, List<SpanCandidate> sink)
    {
        var words = new ArraySegment<Word>(allWords, window.Start, window.End - window.Start);
        var numWords = words.Count;
        var numClasses = labels.Count;

        // the span width is baked into the exported graph: the tensors always use the export's width,
        // and a smaller caller limit only filters what is read back
        var maxWidth = core.Config.MaxWidth;

        var (inputIds, wordsMask) = AssembleInput(core.Config, words, labelSubwords);
        var seqLen = inputIds.Length;

        // span_idx: for start in [0,numWords), w in [0,maxWidth): (start, start+w). num_spans = numWords*maxWidth
        var numSpans = numWords * maxWidth;
        var spanIdx = new long[numSpans * 2];
        var spanMask = new bool[numSpans];
        for (var start = 0; start < numWords; start++)
        {
            for (var w = 0; w < maxWidth; w++)
            {
                var flat = start * maxWidth + w;
                var end = start + w;
                spanIdx[flat * 2] = start;
                spanIdx[flat * 2 + 1] = end;
                spanMask[flat] = end < numWords;
            }
        }

        var attentionMask = new long[seqLen];
        Array.Fill(attentionMask, 1L);

        var session = core.Session;
        var inputs = new List<NamedOnnxValue>(session.InputMetadata.Count);
        foreach (var name in session.InputMetadata.Keys)
        {
            NamedOnnxValue value = name switch
            {
                "attention_mask" => NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(attentionMask, [1, seqLen])),
                "words_mask" => NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(wordsMask, [1, seqLen])),
                "text_lengths" => NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(new long[] { numWords }, [1, 1])),
                "span_idx" => NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(spanIdx, [1, numSpans, 2])),
                "span_mask" => NamedOnnxValue.CreateFromTensor(name, new DenseTensor<bool>(spanMask, [1, numSpans])),
                _ => NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(inputIds, [1, seqLen])),
            };
            inputs.Add(value);
        }

        using var results = session.Run(inputs);
        var logits = results[0].AsEnumerable<float>().ToArray(); // [1, numWords(L), maxWidth(K), numClasses(C)]

        var first = sink.Count;
        EnumerateCandidates(logits, words, labels, numWords, maxWidth, numClasses, threshold, sink, widthLimit);

        // window-local word indices -> indices into the whole text
        for (var i = first; i < sink.Count; i++)
        {
            var c = sink[i];
            sink[i] = c with { WordStart = c.WordStart + window.Start, WordEnd = c.WordEnd + window.Start };
        }
    }

    // assemble [CLS] (<<ENT>> label-subwords)xN <<SEP>> word-subwords... [SEP] + the aligned words_mask
    private static (long[] InputIds, long[] WordsMask) AssembleInput(GlinerConfig config, IReadOnlyList<Word> words, long[][] labelSubwords)
    {
        var ids = new List<long>(64) { config.ClsId };
        var mask = new List<long>(64) { 0 };

        foreach (var label in labelSubwords)
        {
            ids.Add(config.EntTokenId);
            mask.Add(0);
            foreach (var sub in label)
            {
                ids.Add(sub);
                mask.Add(0);
            }
        }

        ids.Add(config.SepTokenId);
        mask.Add(0);

        for (var wi = 0; wi < words.Count; wi++)
        {
            var sub = words[wi].SubwordIds;
            for (var j = 0; j < sub.Length; j++)
            {
                ids.Add(sub[j]);
                mask.Add(j == 0 ? wi + 1 : 0);
            }
        }

        ids.Add(config.SepId);
        mask.Add(0);

        return (ids.ToArray(), mask.ToArray());
    }

    // enumerate (start, width, class) candidates above threshold and valid (start+width < numWords)
    internal static void EnumerateCandidates(
        float[] logits,
        IReadOnlyList<Word> words,
        IReadOnlyList<string> labels,
        int numWords,
        int maxWidth,
        int numClasses,
        float threshold,
        List<SpanCandidate> sink,
        int widthLimit = int.MaxValue)
    {
        // logits laid out as [L, K, C] row-major (batch dim 1 dropped); maxWidth is the layout's K,
        // widthLimit the widest span the caller wants reported
        var widths = Math.Min(maxWidth, widthLimit);
        for (var start = 0; start < numWords; start++)
        {
            for (var w = 0; w < widths; w++)
            {
                var end = start + w;
                if (end >= numWords)
                    continue;

                var baseIdx = (start * maxWidth + w) * numClasses;
                for (var c = 0; c < numClasses; c++)
                {
                    var prob = Sigmoid(logits[baseIdx + c]);
                    if (prob >= threshold)
                    {
                        sink.Add(new SpanCandidate(
                            start, end,
                            words[start].CharStart, words[end].CharEnd,
                            labels[c], prob));
                    }
                }
            }
        }
    }

    // flat greedy: sort by score desc, accept a span only if it does not overlap an accepted one
    // (inclusive word ranges; equal ranges overlap). Returns spans sorted by start word index.
    internal static List<SpanCandidate> GreedyFlatDecode(List<SpanCandidate> candidates) => GreedyDecode(candidates, flatNer: true);

    // greedy selection in score order. Flat: nothing may overlap an accepted span. Nested (gliner's
    // flat_ner=False): a span may lie inside or around an accepted one, but may not repeat its exact
    // range or partially cross it. Returns spans sorted by start word index.
    internal static List<SpanCandidate> GreedyDecode(List<SpanCandidate> candidates, bool flatNer)
    {
        var selected = new List<SpanCandidate>();
        if (candidates.Count == 0)
            return selected;

        var firstWord = int.MaxValue;
        var lastWord = int.MinValue;
        foreach (var c in candidates)
        {
            firstWord = Math.Min(firstWord, c.WordStart);
            lastWord = Math.Max(lastWord, c.WordEnd);
        }

        var selector = new SpanSelector(firstWord, lastWord - firstWord + 1, flatNer);
        foreach (var span in candidates.OrderByDescending(c => c.Score))
        {
            if (selector.TryAccept(span))
                selected.Add(span);
        }

        selected.Sort((a, b) => a.WordStart.CompareTo(b.WordStart));
        return selected;
    }

    // Decides which of a window's spans take part in the final selection. Consecutive windows overlap,
    // and the overlap is divided in the middle: each window "owns" the words up to that point, where
    // it has more context than its neighbour. A span belongs to the window that owns its first word.
    // A span found by another window is dropped when the owning window saw the whole span and so had
    // its own say; it is kept only when the owner could not see all of it.
    internal static void CollectWindowSpans(List<SpanCandidate> windowSpans, IReadOnlyList<Window> windows, int index, List<WindowSpan> sink)
    {
        var window = windows[index];
        var last = windows.Count - 1;

        foreach (var span in windowSpans)
        {
            var owner = index;
            while (owner > 0 && span.WordStart < OwnedFrom(windows, owner))
                owner--;
            while (owner < last && span.WordStart >= OwnedFrom(windows, owner + 1))
                owner++;

            if (owner != index && span.WordStart >= windows[owner].Start && span.WordEnd < windows[owner].End)
                continue;

            // a span touching an inner window edge may be the visible part of something longer
            var truncated = (index > 0 && span.WordStart == window.Start) || (index < last && span.WordEnd == window.End - 1);
            sink.Add(new WindowSpan(span, truncated));
        }
    }

    // the first word window `index` owns: the middle of its overlap with the previous window
    private static int OwnedFrom(IReadOnlyList<Window> windows, int index) =>
        index == 0 ? 0 : (windows[index].Start + windows[index - 1].End) / 2;

    // final selection over the spans of all windows, in text order. Spans that may be cut off by a
    // window edge yield to complete ones; otherwise the higher score wins, as within a window.
    internal static List<SpanCandidate> MergeWindows(List<WindowSpan> spans, int wordCount, bool flatNer)
    {
        var selector = new SpanSelector(0, wordCount, flatNer);
        var selected = new List<SpanCandidate>(spans.Count);
        foreach (var item in spans.OrderBy(s => s.Truncated).ThenByDescending(s => s.Span.Score))
        {
            if (selector.TryAccept(item.Span))
                selected.Add(item.Span);
        }

        selected.Sort((a, b) =>
        {
            var byStart = a.CharStart.CompareTo(b.CharStart);
            return byStart != 0 ? byStart : a.CharEnd.CompareTo(b.CharEnd);
        });
        return selected;
    }

    // mirrors gliner has_overlapping_nested: the same range conflicts, a crossing conflicts, a span
    // inside another does not. Only called for spans that share at least one word.
    private static bool CrossesOrRepeats(SpanCandidate a, SpanCandidate b)
    {
        if (a.WordStart == b.WordStart && a.WordEnd == b.WordEnd)
            return true;

        var aContainsB = a.WordStart <= b.WordStart && a.WordEnd >= b.WordEnd;
        var bContainsA = b.WordStart <= a.WordStart && b.WordEnd >= a.WordEnd;
        return !aContainsB && !bContainsA;
    }

    // Tracks which words accepted spans cover, so a candidate is checked against the spans it touches
    // rather than against every accepted span.
    private sealed class SpanSelector
    {
        private readonly int _firstWord;
        private readonly bool _flat;
        private readonly bool[]? _taken;
        private readonly List<SpanCandidate>?[]? _covering;

        public SpanSelector(int firstWord, int wordCount, bool flat)
        {
            _firstWord = firstWord;
            _flat = flat;
            if (flat)
                _taken = new bool[wordCount];
            else
                _covering = new List<SpanCandidate>?[wordCount];
        }

        public bool TryAccept(SpanCandidate span)
        {
            var from = span.WordStart - _firstWord;
            var to = span.WordEnd - _firstWord;

            if (_flat)
            {
                for (var w = from; w <= to; w++)
                {
                    if (_taken![w])
                        return false;
                }

                for (var w = from; w <= to; w++)
                    _taken![w] = true;

                return true;
            }

            for (var w = from; w <= to; w++)
            {
                if (_covering![w] is not { } accepted)
                    continue;

                foreach (var existing in accepted)
                {
                    if (CrossesOrRepeats(span, existing))
                        return false;
                }
            }

            for (var w = from; w <= to; w++)
                (_covering![w] ??= []).Add(span);

            return true;
        }
    }

    private static Word[] SplitWords(Core core, string text, int tokenLimit)
    {
        var words = new List<Word>();
        foreach (var (start, end) in GlinerWordSplitter.Split(text))
        {
            var subwords = EncodeWord(core, GlinerWordSplitter.Encodable(text, start, end));
            if (subwords.Length == 0)
                continue;

            if (subwords.Length <= tokenLimit)
                words.Add(new Word(start, end, subwords));
            else
                SplitLongWord(core, text, start, end, tokenLimit, words);
        }

        return [.. words];
    }

    // An over-long word (see MaxWordTokens) is taken apart instead of truncated, so that nothing in
    // it goes unscored:
    // at its hyphens and underscores, keeping together as many parts as fit ("x…x_Maria_Gonzalez"
    // still yields the word "Maria_Gonzalez"), and a part that is too long on its own into fixed pieces.
    private static void SplitLongWord(Core core, string text, int start, int end, int tokenLimit, List<Word> words)
    {
        // maximal runs of non-separator characters, and each separator on its own
        var segments = new List<(int Start, int End, bool IsSeparator)>();
        var runStart = start;
        for (var i = start; i < end; i++)
        {
            if (text[i] is not ('-' or '_'))
                continue;

            if (i > runStart)
                segments.Add((runStart, i, false));

            segments.Add((i, i + 1, true));
            runStart = i + 1;
        }

        if (end > runStart)
            segments.Add((runStart, end, false));

        var s = 0;
        while (s < segments.Count)
        {
            var (segmentStart, segmentEnd, isSeparator) = segments[s];
            var subwords = EncodeWord(core, GlinerWordSplitter.Encodable(text, segmentStart, segmentEnd));
            s++;

            if (isSeparator)
            {
                if (subwords.Length > 0)
                    words.Add(new Word(segmentStart, segmentEnd, subwords));

                continue;
            }

            if (subwords.Length > tokenLimit)
            {
                AddPieces(core, text, segmentStart, segmentEnd, LongWordPieceCodePoints, tokenLimit, words);
                continue;
            }

            // extend over "separator(s) + next part" for as long as the whole still fits
            while (true)
            {
                var next = s;
                while (next < segments.Count && segments[next].IsSeparator)
                    next++;

                if (next == s || next >= segments.Count)
                    break;

                var extended = EncodeWord(core, GlinerWordSplitter.Encodable(text, segmentStart, segments[next].End));
                if (extended.Length > tokenLimit)
                    break;

                subwords = extended;
                segmentEnd = segments[next].End;
                s = next + 1;
            }

            if (subwords.Length > 0)
                words.Add(new Word(segmentStart, segmentEnd, subwords));
        }
    }

    private static void AddPieces(Core core, string text, int start, int end, int pieceCodePoints, int tokenLimit, List<Word> words)
    {
        var i = start;
        while (i < end)
        {
            var pieceEnd = i;
            for (var n = 0; n < pieceCodePoints && pieceEnd < end; n++)
            {
                GlinerWordSplitter.Classify(text, pieceEnd, out var length);
                pieceEnd += length;
            }

            var subwords = EncodeWord(core, GlinerWordSplitter.Encodable(text, i, pieceEnd));
            if (subwords.Length > tokenLimit && pieceCodePoints > 1)
            {
                AddPieces(core, text, i, pieceEnd, pieceCodePoints / 2, tokenLimit, words);
            }
            else if (subwords.Length > 0)
            {
                // one code point never needs more tokens than a forward pass holds; the cut is a guard
                words.Add(new Word(i, pieceEnd, subwords.Length > tokenLimit ? subwords[..tokenLimit] : subwords));
            }

            i = pieceEnd;
        }
    }

    // Lays overlapping windows over the words. Each window fits the token budget (prompt + words +
    // trailing [SEP] within MaxTokenLength) and the character cap, and never splits a word. A window
    // shares its last words with the next one - at least twice the widest span where the window is
    // long enough for that - so that every span lies well inside one of the two.
    internal static List<Window> PlanWindows(IReadOnlyList<Word> words, int tokenBudget, int maxChars, int maxSpanWidth)
    {
        var windows = new List<Window>();
        var start = 0;
        while (true)
        {
            var end = start;
            var tokens = 0;
            var chars = 0;
            while (end < words.Count)
            {
                var word = words[end];
                var wordTokens = word.SubwordIds.Length;
                var wordChars = word.CharEnd - word.CharStart;
                if (end > start && (tokens + wordTokens > tokenBudget || chars + wordChars > maxChars))
                    break;

                tokens += wordTokens;
                chars += wordChars;
                end++;
            }

            windows.Add(new Window(start, end));
            if (end >= words.Count)
                return windows;

            // never more than half the window, so every window starts beyond the previous one's middle
            var count = end - start;
            var overlap = Math.Min((count - 1) / 2, Math.Max(2 * maxSpanWidth, count / 5));

            // ...and never so much that the next window has no room for the first word it is there
            // for: every window must reach beyond the previous one
            var next = words[end];
            var sharedTokens = next.SubwordIds.Length;
            var sharedChars = next.CharEnd - next.CharStart;
            var fitting = 0;
            while (fitting < overlap)
            {
                var word = words[end - 1 - fitting];
                sharedTokens += word.SubwordIds.Length;
                sharedChars += word.CharEnd - word.CharStart;
                if (sharedTokens > tokenBudget || sharedChars > maxChars)
                    break;

                fitting++;
            }

            start = end - fitting;
        }
    }

    private static long[] EncodeWord(Core core, string word)
    {
        var ids = core.Tokenizer.EncodeToIds(word);
        if (ids.Count == 0)
            return [];

        var result = new long[ids.Count];
        for (var i = 0; i < ids.Count; i++)
            result[i] = ids[i];
        return result;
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
        public Core(string modelPath, string tokenizerPath, string configPath)
        {
            // the cheap files first: if one fails, no native session has been created yet
            Config = GlinerConfig.Load(configPath);

            using (var tokenizerStream = File.OpenRead(tokenizerPath))
            {
                // content ids only - we insert [CLS]/[SEP]/<<ENT>>/<<SEP>> ids manually, matching the
                // HF is_split_into_words assembly (each word spm-encoded with its own ▁ dummy prefix).
                Tokenizer = SentencePieceTokenizer.Create(
                    tokenizerStream, addBeginningOfSentence: false, addEndOfSentence: false);
            }

            Session = OnnxSessionFactory.Create(modelPath);
        }

        public InferenceSession Session { get; }

        public SentencePieceTokenizer Tokenizer { get; }

        public GlinerConfig Config { get; }

        public void Dispose() => Session.Dispose();
    }

    /// <summary>A text word with its char span and precomputed subword ids.</summary>
    internal readonly record struct Word(int CharStart, int CharEnd, long[] SubwordIds);

    /// <summary>A candidate span during decoding: word indices, char offsets, label and score.</summary>
    internal readonly record struct SpanCandidate(int WordStart, int WordEnd, int CharStart, int CharEnd, string Label, float Score);

    /// <summary>A run of words scored in one forward pass: [Start, End) into the text's words.</summary>
    internal readonly record struct Window(int Start, int End);

    /// <summary>A span selected within one window, and whether a window edge may have cut it short.</summary>
    internal readonly record struct WindowSpan(SpanCandidate Span, bool Truncated);

    /// <summary>The C#-facing model config (special-token ids + max span width) shipped as config.json.</summary>
    private sealed record GlinerConfig(long ClsId, long SepId, long PadId, long EntTokenId, long SepTokenId, int MaxWidth)
    {
        public static GlinerConfig Load(string configPath)
        {
            using var stream = File.OpenRead(configPath);
            using var doc = JsonDocument.Parse(stream);
            var root = doc.RootElement;

            long Get(string name) => root.GetProperty(name).GetInt64();

            var maxWidth = root.TryGetProperty("max_width", out var mw) ? mw.GetInt32() : 12;
            if (maxWidth <= 0)
                throw new InvalidOperationException($"config.json at '{configPath}' has a non-positive max_width.");

            return new GlinerConfig(
                ClsId: Get("cls_id"),
                SepId: Get("sep_id"),
                PadId: Get("pad_id"),
                EntTokenId: Get("ent_token_id"),
                SepTokenId: Get("sep_token_id"),
                MaxWidth: maxWidth);
        }
    }
}
