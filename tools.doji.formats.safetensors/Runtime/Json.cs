using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace Doji.Safetensors {

    /// <summary>
    /// A small JSON reader for the header of a safetensors file, so the package needs no JSON library. Objects become
    /// <c>Dictionary&lt;string, object&gt;</c>, arrays <c>List&lt;object&gt;</c>, integers <c>long</c>, other numbers
    /// <c>double</c>. Throws <see cref="FormatException"/> on invalid JSON.
    /// </summary>
    internal sealed class Json {

        private readonly string _text;
        private int _position;

        private Json(string text) => _text = text;

        public static object Parse(string text) {
            var json = new Json(text);
            object value = json.Value();
            json.SkipWhitespace();
            if (json._position != text.Length) {
                throw json.Error("text after the end of the value");
            }
            return value;
        }

        private object Value() {
            SkipWhitespace();
            if (_position >= _text.Length) {
                throw Error("unexpected end");
            }
            char c = _text[_position];
            switch (c) {
                case '{': return Object();
                case '[': return Array();
                case '"': return String();
                case 't': Literal("true"); return true;
                case 'f': Literal("false"); return false;
                case 'n': Literal("null"); return null;
                default:
                    if (c == '-' || (c >= '0' && c <= '9')) {
                        return Number();
                    }
                    throw Error($"unexpected '{c}'");
            }
        }

        private Dictionary<string, object> Object() {
            var result = new Dictionary<string, object>();
            _position++;
            SkipWhitespace();
            if (Peek('}')) {
                _position++;
                return result;
            }
            while (true) {
                SkipWhitespace();
                if (!Peek('"')) {
                    throw Error("expected a key");
                }
                string key = String();
                SkipWhitespace();
                Expect(':');
                if (!result.TryAdd(key, Value())) {
                    throw Error($"duplicate key \"{key}\"");
                }
                SkipWhitespace();
                if (Peek(',')) {
                    _position++;
                    continue;
                }
                Expect('}');
                return result;
            }
        }

        private List<object> Array() {
            var result = new List<object>();
            _position++;
            SkipWhitespace();
            if (Peek(']')) {
                _position++;
                return result;
            }
            while (true) {
                result.Add(Value());
                SkipWhitespace();
                if (Peek(',')) {
                    _position++;
                    continue;
                }
                Expect(']');
                return result;
            }
        }

        private string String() {
            _position++;
            StringBuilder builder = null;
            int start = _position;
            while (true) {
                if (_position >= _text.Length) {
                    throw Error("unterminated string");
                }
                char c = _text[_position];
                if (c == '"') {
                    string result = builder == null ? _text.Substring(start, _position - start) : builder.Append(_text, start, _position - start).ToString();
                    _position++;
                    return result;
                }
                if (c != '\\') {
                    _position++;
                    continue;
                }
                builder ??= new StringBuilder();
                builder.Append(_text, start, _position - start);
                if (_position + 1 >= _text.Length) {
                    throw Error("unterminated escape");
                }
                char e = _text[_position + 1];
                _position += 2;
                switch (e) {
                    case '"': builder.Append('"'); break;
                    case '\\': builder.Append('\\'); break;
                    case '/': builder.Append('/'); break;
                    case 'b': builder.Append('\b'); break;
                    case 'f': builder.Append('\f'); break;
                    case 'n': builder.Append('\n'); break;
                    case 'r': builder.Append('\r'); break;
                    case 't': builder.Append('\t'); break;
                    case 'u':
                        if (_position + 4 > _text.Length
                            || !ushort.TryParse(_text.Substring(_position, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out ushort code)) {
                            throw Error("invalid \\u escape");
                        }
                        builder.Append((char)code);
                        _position += 4;
                        break;
                    default: throw Error($"invalid escape \\{e}");
                }
                start = _position;
            }
        }

        private object Number() {
            int start = _position;
            bool integer = true;
            while (_position < _text.Length) {
                char c = _text[_position];
                if (c >= '0' && c <= '9' || c == '-' || c == '+') {
                    _position++;
                } else if (c == '.' || c == 'e' || c == 'E') {
                    integer = false;
                    _position++;
                } else {
                    break;
                }
            }
            string s = _text.Substring(start, _position - start);
            if (integer && long.TryParse(s, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long n)) {
                return n;
            }
            if (double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double d)) {
                return d;
            }
            throw Error($"invalid number {s}");
        }

        private void Literal(string word) {
            if (string.CompareOrdinal(_text, _position, word, 0, word.Length) != 0) {
                throw Error($"expected {word}");
            }
            _position += word.Length;
        }

        private void SkipWhitespace() {
            while (_position < _text.Length && _text[_position] is ' ' or '\t' or '\n' or '\r') {
                _position++;
            }
        }

        private bool Peek(char c) => _position < _text.Length && _text[_position] == c;

        private void Expect(char c) {
            if (!Peek(c)) {
                throw Error($"expected '{c}'");
            }
            _position++;
        }

        private FormatException Error(string message) => new($"Invalid JSON at character {_position}: {message}.");
    }
}
