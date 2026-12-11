using System.Text;
using System.Text.RegularExpressions;
using FluentAssertions;
using Xunit;

namespace Kyoto.Tests;

/// <summary>
/// CI-safe tests for the GLiNER word splitter: it must agree with gliner's whitespace splitter regex
/// on ordinary text, and keep whole the words that regex takes apart (Indic vowel signs, characters
/// outside the BMP, words containing invisible format characters).
/// </summary>
public class GlinerWordSplitterTests
{
    private static string[] Words(string text) =>
        [.. GlinerWordSplitter.Split(text).Select(w => text[w.Start..w.End])];

    [Theory]
    [InlineData("Contact Jane Doe in Berlin today.", new[] { "Contact", "Jane", "Doe", "in", "Berlin", "today", "." })]
    [InlineData("Jean-Pierre lives in Aix-en-Provence", new[] { "Jean-Pierre", "lives", "in", "Aix-en-Provence" })]
    [InlineData("user_name=jane_doe;", new[] { "user_name", "=", "jane_doe", ";" })]
    [InlineData("a--b -c d- e-_f", new[] { "a", "-", "-", "b", "-", "c", "d", "-", "e-_f" })]
    [InlineData("  spaces\tand\r\nnewlines  ", new[] { "spaces", "and", "newlines" })]
    [InlineData("Анна Иванова, Москва", new[] { "Анна", "Иванова", ",", "Москва" })]
    [InlineData("张伟住在北京，他", new[] { "张伟住在北京", "，", "他" })]
    [InlineData("", new string[0])]
    public void ShouldSplitLikeTheReferenceSplitter(string text, string[] expected)
    {
        Words(text).Should().Equal(expected);
    }

    // \w+(?:[-_]\w+)*|\S with .NET's \w, which is what the splitter replaced. On text made only of
    // BMP letters, digits, non-spacing marks, punctuation and whitespace the two must agree exactly.
    [Fact]
    public void ShouldAgreeWithTheRegexItReplaced_OnOrdinaryText()
    {
        var regex = new Regex(@"\w+(?:[-_]\w+)*|\S", RegexOptions.CultureInvariant);
        string[] alphabet = ["a", "b", "Z", "é", "ß", "ж", "中", "ا", "7", "0", " ", " ", "\n", "\t", "-", "_", ".", ",", "(", "@", "'", "\u0301", "\u00A0"];
        var random = new Random(20261211);

        for (var round = 0; round < 5000; round++)
        {
            var builder = new StringBuilder();
            var length = random.Next(0, 40);
            for (var i = 0; i < length; i++)
                builder.Append(alphabet[random.Next(alphabet.Length)]);

            var text = builder.ToString();
            var expected = regex.Matches(text).Select(m => (m.Index, m.Index + m.Length)).ToArray();

            GlinerWordSplitter.Split(text).Should().Equal(expected, "text: {0}", text);
        }
    }

    [Theory]
    [InlineData("राहुल शर्मा दिल्ली में", new[] { "राहुल", "शर्मा", "दिल्ली", "में" })] // Devanagari vowel signs (Mc)
    [InlineData("முருகன் செல்வம்", new[] { "முருகன்", "செல்வம்" })] // Tamil
    [InlineData("রহিম উদ্দিন ঢাকায়", new[] { "রহিম", "উদ্দিন", "ঢাকায়" })] // Bengali
    public void ShouldKeepIndicWordsWhole(string text, string[] expected)
    {
        Words(text).Should().Equal(expected);
    }

    [Fact]
    public void ShouldTreatCharactersOutsideTheBmpAsTheCodePointsTheyAre()
    {
        // mathematical bold letters are letters; an emoji is one symbol, not two unpaired surrogates
        Words("𝗝𝗼𝗵𝗻 𝗦𝗺𝗶𝘁𝗵 👍 𠮷田").Should().Equal("𝗝𝗼𝗵𝗻", "𝗦𝗺𝗶𝘁𝗵", "👍", "𠮷田");
    }

    [Fact]
    public void ShouldNeverCutASurrogatePair()
    {
        const string text = "a👩\u200D💻b 🇩🇪𝗝x \uD83D lone";

        foreach (var (start, end) in GlinerWordSplitter.Split(text))
        {
            (start > 0 && char.IsLowSurrogate(text[start]) && char.IsHighSurrogate(text[start - 1])).Should().BeFalse();
            (end < text.Length && char.IsLowSurrogate(text[end]) && char.IsHighSurrogate(text[end - 1])).Should().BeFalse();
        }
    }

    [Fact]
    public void ShouldCoverEveryVisibleCharacterExactlyOnce_OnRandomUnicodeText()
    {
        string[] alphabet = ["a", "Z", "é", "e\u0301", "ж", "中", "क", "ि", "்", "7", "½", " ", "\n", "\u00A0", "\u200B", "\u200C", "\u200D", "\u00AD", "\u2060", "\uFEFF", "-", "_", ".", "(", "👍", "🇩", "𝗝", "𠮷", "\uD83D", "\uDC4D", "\u0000"];
        var random = new Random(7);

        for (var round = 0; round < 5000; round++)
        {
            var builder = new StringBuilder();
            var length = random.Next(0, 30);
            for (var i = 0; i < length; i++)
                builder.Append(alphabet[random.Next(alphabet.Length)]);

            var text = builder.ToString();
            var words = GlinerWordSplitter.Split(text);

            var covered = new bool[text.Length];
            var previousEnd = 0;
            foreach (var (start, end) in words)
            {
                start.Should().BeGreaterThanOrEqualTo(previousEnd, "words are in order and do not overlap");
                end.Should().BeGreaterThan(start).And.BeLessThanOrEqualTo(text.Length);
                previousEnd = end;
                for (var i = start; i < end; i++)
                    covered[i] = true;
            }

            // everything that is not whitespace or an invisible format character belongs to a word
            for (var i = 0; i < text.Length; i++)
            {
                var kind = GlinerWordSplitter.Classify(text, i, out var charLength);
                if (kind is GlinerWordSplitter.CharKind.Word or GlinerWordSplitter.CharKind.Other)
                    covered[i].Should().BeTrue("character {0} must be scored", i);

                i += charLength - 1;
            }
        }
    }

    [Theory]
    [InlineData("Pe\u00ADter No\u00ADvak", new[] { "Pe\u00ADter", "No\u00ADvak" }, new[] { "Peter", "Novak" })] // soft hyphen
    [InlineData("Peter\u2060 Novak\uFEFF", new[] { "Peter", "Novak" }, new[] { "Peter", "Novak" })] // word joiner, BOM at word ends
    [InlineData("\u200EPeter\u200F No\u200Evak", new[] { "Peter", "No\u200Evak" }, new[] { "Peter", "Novak" })] // directional marks
    [InlineData("Jean-\u00ADPierre", new[] { "Jean-\u00ADPierre" }, new[] { "Jean-Pierre" })]
    public void ShouldLookThroughInvisibleFormatCharacters(string text, string[] expectedWords, string[] expectedEncodable)
    {
        var words = GlinerWordSplitter.Split(text);

        words.Select(w => text[w.Start..w.End]).Should().Equal(expectedWords);
        words.Select(w => GlinerWordSplitter.Encodable(text, w.Start, w.End)).Should().Equal(expectedEncodable);
    }

    [Fact]
    public void ShouldKeepJoinersInsideAWord_AndSeparateAtAZeroWidthSpace()
    {
        // the zero-width non-joiner is part of Persian spelling and goes to the tokenizer as is
        const string persian = "علی\u200Cرضا محمدی";
        var words = GlinerWordSplitter.Split(persian);
        words.Should().HaveCount(2);
        GlinerWordSplitter.Encodable(persian, words[0].Start, words[0].End).Should().Be("علی\u200Cرضا");

        // the zero-width space is how unspaced scripts mark word boundaries
        Words("สมชาย\u200Bใจดี").Should().Equal("สมชาย", "ใจดี");
        Words("\u200D\u200C alone \u200B").Should().Equal("alone");
    }
}
