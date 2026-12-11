using FluentAssertions;
using Xunit;
using Word = Kyoto.GlinerModelSession.Word;
using SpanCandidate = Kyoto.GlinerModelSession.SpanCandidate;
using Window = Kyoto.GlinerModelSession.Window;
using WindowSpan = Kyoto.GlinerModelSession.WindowSpan;

namespace Kyoto.Tests;

/// <summary>
/// CI-safe tests for how a long text is laid out in overlapping windows and how the windows' spans
/// are combined, plus the nested decode mode and the caller's span-width limit. No model required.
/// </summary>
public class GlinerWindowingTests
{
    // words of five characters separated by one space, one token each unless stated otherwise
    private static Word[] MakeWords(int count, Func<int, int>? tokens = null) =>
        [.. Enumerable.Range(0, count).Select(i => new Word(i * 6, i * 6 + 5, new long[tokens?.Invoke(i) ?? 1]))];

    private static SpanCandidate Span(int wordStart, int wordEnd, float score, string label = "person") =>
        new(wordStart, wordEnd, wordStart * 6, wordEnd * 6 + 5, label, score);

    [Fact]
    public void PlanWindows_ShouldUseOneWindow_WhenEverythingFits()
    {
        GlinerModelSession.PlanWindows(MakeWords(50), tokenBudget: 100, maxChars: 1000, maxSpanWidth: 12)
            .Should().Equal(new Window(0, 50));
    }

    [Theory]
    [InlineData(1000, 100, 100_000, 12)] // the token budget binds
    [InlineData(1000, 10_000, 400, 12)] // the character cap binds
    [InlineData(1000, 37, 211, 12)]
    [InlineData(500, 8, 100_000, 12)] // budget too small for the usual overlap
    [InlineData(300, 3, 100_000, 2)]
    [InlineData(40, 1, 100_000, 12)] // one word per window: no room for any overlap
    public void PlanWindows_ShouldCoverEveryWord_FitTheBudgets_OverlapAndMakeProgress(int wordCount, int tokenBudget, int maxChars, int maxSpanWidth)
    {
        var words = MakeWords(wordCount, i => 1 + i % 3);

        var windows = GlinerModelSession.PlanWindows(words, tokenBudget, maxChars, maxSpanWidth);

        windows[0].Start.Should().Be(0);
        windows[^1].End.Should().Be(wordCount);
        for (var i = 0; i < windows.Count; i++)
        {
            var (start, end) = (windows[i].Start, windows[i].End);
            end.Should().BeGreaterThan(start);

            // a window holds more than one word only if all of them fit
            if (end - start > 1)
            {
                words[start..end].Sum(w => w.SubwordIds.Length).Should().BeLessThanOrEqualTo(tokenBudget);
                words[start..end].Sum(w => w.CharEnd - w.CharStart).Should().BeLessThanOrEqualTo(maxChars);
            }

            if (i == 0)
                continue;

            start.Should().BeGreaterThan(windows[i - 1].Start, "every window must make progress");
            end.Should().BeGreaterThan(windows[i - 1].End);
            start.Should().BeLessThanOrEqualTo(windows[i - 1].End, "no word may fall between two windows");

            // the overlap is at least twice the widest span wherever the previous window is long enough
            // and the shared words leave room for the next one
            var previous = windows[i - 1].End - windows[i - 1].Start;
            var overlap = windows[i - 1].End - start;
            var wanted = Math.Min(2 * maxSpanWidth, (previous - 1) / 2);
            var roomFor = 0;
            var tokens = words[windows[i - 1].End].SubwordIds.Length;
            var chars = 5;
            while (roomFor < wanted)
            {
                tokens += words[windows[i - 1].End - 1 - roomFor].SubwordIds.Length;
                chars += 5;
                if (tokens > tokenBudget || chars > maxChars)
                    break;

                roomFor++;
            }

            overlap.Should().BeGreaterThanOrEqualTo(roomFor);
        }
    }

    [Fact]
    public void PlanWindows_ShouldAlwaysReachBeyondThePreviousWindow_WhenTheSharedWordsNearlyFillTheBudget()
    {
        // light words, then heavy ones: the words a window would share with the next one cost almost
        // the whole budget, so the overlap has to shrink for the next window to get anywhere
        var words = MakeWords(400, i => i % 40 < 20 ? 1 : 9);

        var windows = GlinerModelSession.PlanWindows(words, tokenBudget: 100, maxChars: 100_000, maxSpanWidth: 12);

        windows[^1].End.Should().Be(400);
        for (var i = 1; i < windows.Count; i++)
        {
            windows[i].Start.Should().BeGreaterThan(windows[i - 1].Start).And.BeLessThanOrEqualTo(windows[i - 1].End);
            windows[i].End.Should().BeGreaterThan(windows[i - 1].End, "a window that adds no new word is a wasted forward pass");
            words[windows[i].Start..windows[i].End].Sum(w => w.SubwordIds.Length).Should().BeLessThanOrEqualTo(100);
        }
    }

    [Fact]
    public void ShouldTakeTheWholeSpanFromTheNextWindow_WhenTheFirstWindowSawOnlyItsBeginning()
    {
        // windows [0,100) and [60,160): the name is words 99-100, cut by the first window's end
        Window[] windows = [new(0, 100), new(60, 160)];
        var sink = new List<WindowSpan>();

        GlinerModelSession.CollectWindowSpans([Span(99, 99, 0.80f, "location")], windows, 0, sink);
        GlinerModelSession.CollectWindowSpans([Span(99, 100, 0.99f)], windows, 1, sink);
        var merged = GlinerModelSession.MergeWindows(sink, wordCount: 160, flatNer: true);

        merged.Should().ContainSingle().Which.Should().Be(Span(99, 100, 0.99f));
    }

    [Fact]
    public void ShouldPreferTheCompleteSpan_EvenWhenTheFragmentScoresHigher()
    {
        // no overlap to speak of, so neither window can overrule the other: the fragment that touches
        // a window edge must yield to the span that does not
        Window[] windows = [new(0, 100), new(98, 200)];
        var sink = new List<WindowSpan>();

        GlinerModelSession.CollectWindowSpans([Span(97, 99, 0.95f)], windows, 0, sink);
        GlinerModelSession.CollectWindowSpans([Span(99, 101, 0.60f)], windows, 1, sink);
        var merged = GlinerModelSession.MergeWindows(sink, wordCount: 200, flatNer: true);

        merged.Should().ContainSingle().Which.Should().Be(Span(99, 101, 0.60f));
    }

    [Fact]
    public void ShouldReportASpanOnce_WhenBothWindowsFoundItInTheirOverlap()
    {
        Window[] windows = [new(0, 100), new(60, 160)];
        var sink = new List<WindowSpan>();

        // first half of the overlap belongs to the first window, second half to the second
        GlinerModelSession.CollectWindowSpans([Span(65, 66, 0.90f), Span(90, 91, 0.70f)], windows, 0, sink);
        GlinerModelSession.CollectWindowSpans([Span(65, 66, 0.95f), Span(90, 91, 0.97f)], windows, 1, sink);
        var merged = GlinerModelSession.MergeWindows(sink, wordCount: 160, flatNer: true);

        merged.Should().Equal(Span(65, 66, 0.90f), Span(90, 91, 0.97f));
    }

    [Fact]
    public void ShouldLetTheOwningWindowDecide_WhenTheOtherWindowDisagrees()
    {
        Window[] windows = [new(0, 100), new(60, 160)];
        var sink = new List<WindowSpan>();

        // the first window owns word 65 and saw nothing there; the second, with little context to the
        // left of it, reports a span. The first window saw those words whole, so its verdict stands.
        GlinerModelSession.CollectWindowSpans([], windows, 0, sink);
        GlinerModelSession.CollectWindowSpans([Span(65, 66, 0.70f)], windows, 1, sink);

        GlinerModelSession.MergeWindows(sink, wordCount: 160, flatNer: true).Should().BeEmpty();
    }

    [Fact]
    public void ShouldKeepTheResultFlat_AcrossWindows()
    {
        Window[] windows = [new(0, 100), new(60, 160)];
        var sink = new List<WindowSpan>();

        // owned by different windows (79 < 80 <= 81) and overlapping each other
        GlinerModelSession.CollectWindowSpans([Span(78, 81, 0.70f)], windows, 0, sink);
        GlinerModelSession.CollectWindowSpans([Span(80, 83, 0.90f)], windows, 1, sink);

        GlinerModelSession.MergeWindows(sink, wordCount: 160, flatNer: true)
            .Should().ContainSingle().Which.Should().Be(Span(80, 83, 0.90f));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MergedOutput_ShouldNeverHoldConflictingSpans_OnRandomWindowsAndSpans(bool flatNer)
    {
        var random = new Random(11);
        for (var round = 0; round < 2000; round++)
        {
            // random overlapping windows over 300 words
            var windows = new List<Window>();
            var start = 0;
            while (true)
            {
                var end = Math.Min(300, start + random.Next(5, 80));
                windows.Add(new Window(start, end));
                if (end == 300)
                    break;

                start = end - random.Next(0, (end - start - 1) / 2 + 1);
            }

            var sink = new List<WindowSpan>();
            for (var w = 0; w < windows.Count; w++)
            {
                var candidates = new List<SpanCandidate>();
                var count = random.Next(0, 12);
                for (var i = 0; i < count; i++)
                {
                    var from = random.Next(windows[w].Start, windows[w].End);
                    var to = Math.Min(windows[w].End - 1, from + random.Next(0, 6));
                    candidates.Add(Span(from, to, (float)random.NextDouble(), random.Next(2) == 0 ? "person" : "location"));
                }

                GlinerModelSession.CollectWindowSpans(GlinerModelSession.GreedyDecode(candidates, flatNer), windows, w, sink);
            }

            var merged = GlinerModelSession.MergeWindows(sink, 300, flatNer);

            for (var i = 0; i < merged.Count; i++)
            {
                for (var j = i + 1; j < merged.Count; j++)
                {
                    var (a, b) = (merged[i], merged[j]);
                    var disjoint = a.WordEnd < b.WordStart || b.WordEnd < a.WordStart;
                    if (flatNer)
                    {
                        disjoint.Should().BeTrue("flat output never overlaps");
                        continue;
                    }

                    var sameRange = a.WordStart == b.WordStart && a.WordEnd == b.WordEnd;
                    var nested = (a.WordStart <= b.WordStart && a.WordEnd >= b.WordEnd) || (b.WordStart <= a.WordStart && b.WordEnd >= a.WordEnd);
                    (disjoint || (nested && !sameRange)).Should().BeTrue("nested output never repeats a range or lets spans cross");
                }
            }
        }
    }

    [Fact]
    public void GreedyDecode_Nested_ShouldKeepContainedAndContainingSpans_ButNotCrossingOrRepeatedOnes()
    {
        var candidates = new List<SpanCandidate>
        {
            Span(2, 3, 0.97f), // "Maria Gonzalez-Novak"
            Span(2, 6, 0.95f), // "... (née Schmidt)" - contains the first
            Span(3, 3, 0.90f, "location"), // inside both
            Span(3, 8, 0.85f), // crosses the second: starts inside it, ends outside
            Span(2, 3, 0.80f, "organization"), // same range as the first
        };

        GlinerModelSession.GreedyDecode(candidates, flatNer: false)
            .Should().BeEquivalentTo([Span(2, 3, 0.97f), Span(2, 6, 0.95f), Span(3, 3, 0.90f, "location")]);
        GlinerModelSession.GreedyDecode(candidates, flatNer: true)
            .Should().Equal(Span(2, 3, 0.97f));
    }

    [Fact]
    public void EnumerateCandidates_ShouldNotReportSpansWiderThanTheCallersLimit()
    {
        // layout width 3; every span of every width is "hot"
        var words = MakeWords(4);
        var logits = new float[4 * 3 * 1];
        Array.Fill(logits, 10f);

        var all = new List<SpanCandidate>();
        var limited = new List<SpanCandidate>();
        GlinerModelSession.EnumerateCandidates(logits, words, ["person"], 4, 3, 1, 0.5f, all);
        GlinerModelSession.EnumerateCandidates(logits, words, ["person"], 4, 3, 1, 0.5f, limited, widthLimit: 2);

        all.Max(c => c.WordEnd - c.WordStart).Should().Be(2);
        limited.Should().NotBeEmpty().And.OnlyContain(c => c.WordEnd - c.WordStart <= 1);
    }
}
