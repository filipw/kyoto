using System.Globalization;
using System.Text;

namespace Kyoto;

/// <summary>
/// Splits text into the "words" a GLiNER model scores spans over. This follows gliner's
/// <c>words_splitter_type: "whitespace"</c> (<c>\w+(?:[-_]\w+)*|\S</c>): a run of word characters,
/// optionally joined by single hyphens or underscores, is one word, and any other non-space character
/// is a word of its own. It works on Unicode code points rather than UTF-16 code units and differs
/// from a plain regex in the places where the regex loses text:
/// <list type="bullet">
/// <item>A word character is any letter, mark or number. Spacing vowel signs (category Mc) are part of
/// the word, so Devanagari, Bengali, Tamil and other Indic words stay whole instead of falling apart
/// at every vowel sign.</item>
/// <item>Characters outside the Basic Multilingual Plane are classified as the code points they are,
/// so mathematical alphanumerics and rare CJK ideographs are scored rather than dropped as two
/// unpaired surrogates.</item>
/// <item>Invisible format characters (soft hyphen, word joiner, byte-order mark, directional marks)
/// are transparent: inside a word they neither end it nor become a word, and they are left out of
/// the text handed to the tokenizer. The word's character range still covers them.</item>
/// <item>The zero-width joiner and non-joiner stay inside the word and are passed to the tokenizer,
/// which knows how to treat them; the zero-width space separates words like any other space.</item>
/// </list>
/// </summary>
internal static class GlinerWordSplitter
{
    internal enum CharKind
    {
        /// <summary>Separates words and is never part of one.</summary>
        Space,

        /// <summary>Invisible; does not end a word and is not given to the tokenizer.</summary>
        Ignorable,

        /// <summary>Part of a word.</summary>
        Word,

        /// <summary>Invisible joiner: part of a word when between word characters, otherwise skipped.</summary>
        Joiner,

        /// <summary>A word of its own (punctuation, symbols, anything else).</summary>
        Other,
    }

    /// <summary>Returns the character ranges of the words in <paramref name="text"/>, in order.</summary>
    public static List<(int Start, int End)> Split(string text)
    {
        var words = new List<(int Start, int End)>();
        var i = 0;
        while (i < text.Length)
        {
            var kind = Classify(text, i, out var length);
            if (kind == CharKind.Word)
            {
                var end = ScanWord(text, i + length);
                words.Add((i, end));
                i = end;
            }
            else
            {
                if (kind == CharKind.Other)
                    words.Add((i, i + length));

                i += length;
            }
        }

        return words;
    }

    // text[..start] ends with a word character; returns where the word ends (after its last word
    // character). Invisible characters and a single hyphen are crossed only when a word character
    // follows, so they are never left dangling at the end of a word.
    private static int ScanWord(string text, int start)
    {
        var end = start;
        var i = start;
        var hyphenCrossed = false;
        while (i < text.Length)
        {
            var kind = Classify(text, i, out var length);
            if (kind == CharKind.Word)
            {
                i += length;
                end = i;
                hyphenCrossed = false;
            }
            else if (kind is CharKind.Ignorable or CharKind.Joiner)
            {
                i += length;
            }
            else if (text[i] == '-' && !hyphenCrossed)
            {
                // "\w+(?:[-_]\w+)*": one hyphen between two runs of word characters ('_' is a word
                // character already)
                hyphenCrossed = true;
                i++;
            }
            else
            {
                break;
            }
        }

        return end;
    }

    /// <summary>
    /// Returns the text of the word at [<paramref name="start"/>, <paramref name="end"/>) as it is
    /// given to the tokenizer: without the invisible format characters inside it.
    /// </summary>
    public static string Encodable(string text, int start, int end)
    {
        StringBuilder? builder = null;
        var i = start;
        while (i < end)
        {
            var kind = Classify(text, i, out var length);
            if (kind == CharKind.Ignorable)
            {
                builder ??= new StringBuilder(end - start).Append(text, start, i - start);
            }
            else
            {
                builder?.Append(text, i, length);
            }

            i += length;
        }

        return builder is null ? text.Substring(start, end - start) : builder.ToString();
    }

    /// <summary>Classifies the code point at <paramref name="index"/> and reports its UTF-16 length.</summary>
    internal static CharKind Classify(string text, int index, out int length)
    {
        var c = text[index];
        int codePoint = c;
        length = 1;
        if (char.IsHighSurrogate(c) && index + 1 < text.Length && char.IsLowSurrogate(text[index + 1]))
        {
            codePoint = char.ConvertToUtf32(c, text[index + 1]);
            length = 2;
        }

        if (length == 1 && char.IsWhiteSpace(c))
            return CharKind.Space;

        switch (codePoint)
        {
            case 0x200B: // zero width space: a word separator by definition
                return CharKind.Space;
            case 0x200C: // zero width non-joiner
            case 0x200D: // zero width joiner
                return CharKind.Joiner;
        }

        switch (CharUnicodeInfo.GetUnicodeCategory(codePoint))
        {
            case UnicodeCategory.UppercaseLetter:
            case UnicodeCategory.LowercaseLetter:
            case UnicodeCategory.TitlecaseLetter:
            case UnicodeCategory.ModifierLetter:
            case UnicodeCategory.OtherLetter:
            case UnicodeCategory.NonSpacingMark:
            case UnicodeCategory.SpacingCombiningMark:
            case UnicodeCategory.EnclosingMark:
            case UnicodeCategory.DecimalDigitNumber:
            case UnicodeCategory.LetterNumber:
            case UnicodeCategory.OtherNumber:
            case UnicodeCategory.ConnectorPunctuation:
                return CharKind.Word;
            case UnicodeCategory.Format:
                return CharKind.Ignorable;
            default:
                // punctuation, symbols, controls, unpaired surrogates, unassigned
                return CharKind.Other;
        }
    }
}
