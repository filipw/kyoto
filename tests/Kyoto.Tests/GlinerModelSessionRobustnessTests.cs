using FluentAssertions;
using Xunit;

namespace Kyoto.Tests;

/// <summary>
/// Gated tests (same env vars as <see cref="GlinerModelSessionPoolingTests"/>) for behaviour that only
/// shows with the real model: long texts, scripts and characters the word splitter used to lose, the
/// nested decode mode, and handle lifetime.
/// </summary>
public class GlinerModelSessionRobustnessTests
{
    private static readonly string[] Labels = ["person", "organization", "location", "date"];

    private static GlinerModelSession Acquire(int maxTokenLength = 384, int maxSpanWidth = 12, int maxChunkChars = 1200) =>
        GlinerModelSession.Acquire(
            Environment.GetEnvironmentVariable("KYOTO_GLINER_ONNX_MODEL_PATH")!,
            Environment.GetEnvironmentVariable("KYOTO_GLINER_TOKENIZER_PATH")!,
            Environment.GetEnvironmentVariable("KYOTO_GLINER_CONFIG_PATH")!,
            maxTokenLength, maxSpanWidth, maxChunkChars);

    private static string[] Found(GlinerModelSession session, string text, string label, bool flatNer = true) =>
        [.. session.Predict(text, Labels, 0.5f, flatNer).Where(s => s.Label == label).Select(s => text[s.CharStart..s.CharEnd])];

    [GlinerModelFact]
    public void ShouldFindEveryName_InATextOfManyWindows()
    {
        // 23 KB, some twenty forward passes. Before windows overlapped, a name lying across a cut
        // ("...met Peter | Novak in...") was returned in pieces or not at all.
        const string paragraph = "On 3 March 2031 Maria Gonzalez from Northwind Traders met Peter Novak in Lisbon to review the contract and the delivery schedule for the coming quarter. ";
        var text = string.Concat(Enumerable.Repeat(paragraph, 150));
        using var session = Acquire();

        var spans = session.Predict(text, Labels, 0.5f);

        var found = spans.Select(s => (s.CharStart, s.CharEnd, s.Label)).ToHashSet();
        for (var i = 0; i < 150; i++)
        {
            foreach (var (name, label) in new[] { ("Maria Gonzalez", "person"), ("Peter Novak", "person"), ("Northwind Traders", "organization"), ("Lisbon", "location") })
            {
                var at = i * paragraph.Length + paragraph.IndexOf(name, StringComparison.Ordinal);
                found.Should().Contain((at, at + name.Length, label), "paragraph {0} mentions {1}", i, name);
            }
        }

        for (var i = 1; i < spans.Count; i++)
            spans[i].CharStart.Should().BeGreaterThanOrEqualTo(spans[i - 1].CharEnd, "flat output has no overlapping spans");
    }

    [GlinerModelFact]
    public void ShouldGiveTheSameAnswer_ForOneWindowOrMany()
    {
        // twelve different sentences; a small character cap forces several overlapping windows
        string[] people = ["Maria Gonzalez", "Peter Novak", "Anna Schmidt", "John Miller", "Laura Rossi", "David Cohen", "Sofia Jensen", "Tomas Horvat", "Emma Dubois", "Lukas Weber", "Nina Petrova", "Oscar Lindqvist"];
        string[] cities = ["Lisbon", "Vienna", "Hamburg", "Boston", "Milan", "Haifa", "Aarhus", "Zagreb", "Lyon", "Zurich", "Sofia", "Uppsala"];
        var text = string.Concat(people.Select((p, i) => $"Last week {p} travelled to {cities[i]} to sign the lease for the new office. "));
        using var whole = Acquire(maxChunkChars: 100_000, maxTokenLength: 2048);
        using var windowed = Acquire(maxChunkChars: 300);

        var expected = Found(whole, text, "person");
        var actual = Found(windowed, text, "person");

        expected.Should().Equal(people);
        actual.Should().Equal(people);
        Found(windowed, text, "location").Should().Equal(Found(whole, text, "location"));
    }

    [GlinerModelTheory]
    [InlineData("राहुल शर्मा दिल्ली में रहते हैं और टाटा में काम करते हैं।", "राहुल शर्मा")] // Devanagari
    [InlineData("முருகன் செல்வம் சென்னையில் வசிக்கிறார்.", "முருகன் செல்வம்")] // Tamil
    [InlineData("রহিম উদ্দিন ঢাকায় থাকেন।", "রহিম উদ্দিন")] // Bengali
    [InlineData("The con\u00ADtract was signed by Pe\u00ADter No\u00ADvak in Lis\u00ADbon.", "Pe\u00ADter No\u00ADvak")] // soft hyphens
    [InlineData("Der Brief ging an Frau Hanne\u00ADlore Schwarzen\u00ADberger.", "Frau Hanne\u00ADlore Schwarzen\u00ADberger")]
    [InlineData("Please contact 𝗝𝗼𝗵𝗻 𝗦𝗺𝗶𝘁𝗵 in Berlin tomorrow.", "𝗝𝗼𝗵𝗻 𝗦𝗺𝗶𝘁𝗵")] // outside the BMP
    [InlineData("علی\u200Cرضا محمدی در تهران زندگی می\u200Cکند.", "علی\u200Cرضا محمدی")] // Persian, zero-width non-joiner
    [InlineData("Klaus Müller arbeitet bei der Siemens AG in München.", "Klaus Müller")]
    public void ShouldFindTheWholeName(string text, string name)
    {
        using var session = Acquire();

        Found(session, text, "person").Should().Equal(name);
    }

    [GlinerModelFact]
    public void ShouldScoreWhatFollowsAGiantUnbrokenToken()
    {
        var text = "id=" + new string('x', 2690) + "_Maria_Gonzalez lives in Lisbon.";
        using var session = Acquire();

        Found(session, text, "person").Should().Equal("Maria_Gonzalez");
        Found(session, text, "location").Should().Equal("Lisbon");
    }

    [GlinerModelFact]
    public void NestedDecode_ShouldAlsoReturnTheWiderSpan_ThatFlatDecodeDrops()
    {
        const string text = "Her name is Maria Gonzalez-Novak (née Schmidt).";
        using var session = Acquire();

        Found(session, text, "person").Should().Equal("Maria Gonzalez-Novak");
        Found(session, text, "person", flatNer: false).Should().Equal("Maria Gonzalez-Novak", "Maria Gonzalez-Novak (née Schmidt)");
    }

    [GlinerModelFact]
    public void ShouldHonourASpanWidthBelowTheExportedOne()
    {
        // the graph has its width baked in; a smaller limit used to fail inside ONNX Runtime
        const string text = "The meeting with Maria de los Angeles Garcia Lopez took place in Lisbon.";
        using var narrow = Acquire(maxSpanWidth: 1);

        var spans = narrow.Predict(text, Labels, 0.5f);

        spans.Should().NotBeEmpty();
        spans.Select(s => text[s.CharStart..s.CharEnd]).Should().OnlyContain(word => !word.Contains(' '));
    }

    [GlinerModelFact]
    public void HandlesWithDifferentCaps_ShouldShareOneLoadedModel_AndDisposeIndependently()
    {
        using var keepAlive = Acquire();
        var loaded = GlinerModelSession.ActiveSessionCount;

        var other = Acquire(maxTokenLength: 256, maxSpanWidth: 8, maxChunkChars: 600);
        GlinerModelSession.ActiveSessionCount.Should().Be(loaded, "caps belong to the handle, not to the loaded model");

        other.Dispose();
        other.Dispose();
        other.Dispose();

        // a handle disposed three times must have released one reference, not three
        Found(keepAlive, "Contact Jane Doe in Berlin today.", "person").Should().Equal("Jane Doe");
        var act = () => other.Predict("Contact Jane Doe.", Labels, 0.5f);
        act.Should().Throw<ObjectDisposedException>();
    }

    [GlinerModelFact]
    public async Task DisposingAHandleDuringAPrediction_ShouldLetThePredictionFinish()
    {
        // used to free the native session under the running thread and take the process down with it
        var text = string.Concat(Enumerable.Repeat("Jane Doe moved to Berlin last week. ", 120));
        using var started = new ManualResetEventSlim();
        var session = Acquire();

        var prediction = Task.Run(() =>
        {
            started.Set();
            return session.Predict(text, Labels, 0.5f);
        });
        started.Wait();
        await Task.Delay(300);
        session.Dispose();

        (await prediction).Count(s => s.Label == "person").Should().Be(120);
        var act = () => session.Predict("Contact Jane Doe.", Labels, 0.5f);
        act.Should().Throw<ObjectDisposedException>();
    }

    [GlinerModelFact]
    public void ShouldObserveCancellation_AndRejectANaNThreshold()
    {
        using var session = Acquire();
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();

        var cancel = () => session.Predict("Contact Jane Doe in Berlin today.", Labels, 0.5f, flatNer: true, cancelled.Token);
        var nan = () => session.Predict("Contact Jane Doe in Berlin today.", Labels, float.NaN);

        cancel.Should().Throw<OperationCanceledException>();
        nan.Should().Throw<ArgumentOutOfRangeException>();
    }
}

/// <summary>Skip theory attribute that checks for GLiNER model availability via environment variables.</summary>
[AttributeUsage(AttributeTargets.Method)]
public sealed class GlinerModelTheoryAttribute : Xunit.TheoryAttribute
{
    public GlinerModelTheoryAttribute()
    {
        if (new GlinerModelFactAttribute().Skip is { } skip)
            Skip = skip;
    }
}
