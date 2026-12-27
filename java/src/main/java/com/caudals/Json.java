package com.caudals;

import java.lang.reflect.Array;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.UnaryOperator;

/** JSON as maps, lists, texts, numbers and booleans. */
final class Json {
    private static final int DEEPEST = 64;

    private Json() {}

    /** A copy with only what JSON has, and every text passed through a function. */
    static Object copy(Object value, UnaryOperator<String> text) {
        return copy(value, text, 0);
    }

    private static Object copy(Object value, UnaryOperator<String> text, int depth) {
        if (value == null || value instanceof Boolean) return value;
        if (value instanceof Number) {
            double number = ((Number) value).doubleValue();
            return Double.isNaN(number) || Double.isInfinite(number) ? value.toString() : value;
        }
        if (value instanceof Optional) return copy(((Optional<?>) value).orElse(null), text, depth);
        if (depth > DEEPEST) return "[too deep]";
        if (value instanceof Map) {
            Map<String, Object> out = new LinkedHashMap<>();
            ((Map<?, ?>) value).forEach((key, inner) -> out.put(String.valueOf(key), copy(inner, text, depth + 1)));
            return out;
        }
        if (value instanceof Iterable) {
            List<Object> out = new ArrayList<>();
            for (Object inner : (Iterable<?>) value) out.add(copy(inner, text, depth + 1));
            return out;
        }
        if (value instanceof byte[]) return "[" + ((byte[]) value).length + " bytes]";
        if (value.getClass().isArray()) {
            List<Object> out = new ArrayList<>();
            for (int i = 0; i < Array.getLength(value); i++) out.add(copy(Array.get(value, i), text, depth + 1));
            return out;
        }
        return text.apply(value.toString());
    }

    static String write(Object value) {
        StringBuilder out = new StringBuilder();
        write(copy(value, UnaryOperator.identity()), out);
        return out.toString();
    }

    private static void write(Object value, StringBuilder out) {
        if (value instanceof Map) {
            char before = '{';
            for (Map.Entry<?, ?> entry : ((Map<?, ?>) value).entrySet()) {
                quote(entry.getKey().toString(), out.append(before));
                write(entry.getValue(), out.append(':'));
                before = ',';
            }
            out.append(before == '{' ? "{}" : "}");
        } else if (value instanceof List) {
            char before = '[';
            for (Object inner : (List<?>) value) {
                write(inner, out.append(before));
                before = ',';
            }
            out.append(before == '[' ? "[]" : "]");
        } else if (value instanceof String) {
            quote((String) value, out);
        } else if (value instanceof Double || value instanceof Float) {
            double number = ((Number) value).doubleValue();
            if (number == Math.rint(number) && Math.abs(number) < 1e15) out.append((long) number);
            else out.append(value);
        } else {
            out.append(value);
        }
    }

    private static void quote(String text, StringBuilder out) {
        out.append('"');
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == '"' || c == '\\') out.append('\\').append(c);
            else if (c == '\n') out.append("\\n");
            else if (c == '\r') out.append("\\r");
            else if (c == '\t') out.append("\\t");
            else if (c < ' ' || (Character.isSurrogate(c) && !paired(text, i))) out.append(String.format("\\u%04x", (int) c));
            else out.append(c);
        }
        out.append('"');
    }

    private static boolean paired(String text, int i) {
        return Character.isHighSurrogate(text.charAt(i))
                ? i + 1 < text.length() && Character.isLowSurrogate(text.charAt(i + 1))
                : i > 0 && Character.isHighSurrogate(text.charAt(i - 1));
    }

    static Object read(byte[] body) {
        Reader reader = new Reader(new String(body, StandardCharsets.UTF_8));
        Object value = reader.value(0);
        reader.space();
        if (reader.at < reader.text.length()) throw reader.wrong();
        return value;
    }

    private static final class Reader {
        private final String text;
        private int at;

        Reader(String text) {
            this.text = text;
        }

        Object value(int depth) {
            if (depth > 512) throw wrong();
            space();
            char c = peek();
            if (c == '{') {
                Map<String, Object> out = new LinkedHashMap<>();
                at++;
                space();
                if (take('}')) return out;
                do {
                    space();
                    if (peek() != '"') throw wrong();
                    String key = string();
                    space();
                    if (!take(':')) throw wrong();
                    out.put(key, value(depth + 1));
                    space();
                } while (take(','));
                if (!take('}')) throw wrong();
                return out;
            }
            if (c == '[') {
                List<Object> out = new ArrayList<>();
                at++;
                space();
                if (take(']')) return out;
                do {
                    out.add(value(depth + 1));
                    space();
                } while (take(','));
                if (!take(']')) throw wrong();
                return out;
            }
            if (c == '"') return string();
            int from = at;
            while (at < text.length() && ",]} \t\r\n".indexOf(text.charAt(at)) < 0) at++;
            String word = text.substring(from, at);
            switch (word) {
                case "null": return null;
                case "true": return true;
                case "false": return false;
                default: return number(word);
            }
        }

        private Object number(String word) {
            try {
                if (word.indexOf('.') >= 0 || word.indexOf('e') >= 0 || word.indexOf('E') >= 0) return new BigDecimal(word).doubleValue();
                BigInteger whole = new BigInteger(word);
                return whole.bitLength() < 64 ? (Object) whole.longValue() : whole;
            } catch (NumberFormatException no) {
                throw wrong();
            }
        }

        private String string() {
            StringBuilder out = new StringBuilder();
            at++;
            while (true) {
                char c = next();
                if (c == '"') return out.toString();
                if (c != '\\') {
                    out.append(c);
                    continue;
                }
                c = next();
                switch (c) {
                    case 'n': out.append('\n'); break;
                    case 't': out.append('\t'); break;
                    case 'r': out.append('\r'); break;
                    case 'b': out.append('\b'); break;
                    case 'f': out.append('\f'); break;
                    case 'u':
                        if (at + 4 > text.length()) throw wrong();
                        try {
                            out.append((char) Integer.parseInt(text.substring(at, at + 4), 16));
                        } catch (NumberFormatException no) {
                            throw wrong();
                        }
                        at += 4;
                        break;
                    default: out.append(c);
                }
            }
        }

        private char peek() {
            if (at >= text.length()) throw wrong();
            return text.charAt(at);
        }

        private char next() {
            char c = peek();
            at++;
            return c;
        }

        private boolean take(char c) {
            if (at < text.length() && text.charAt(at) == c) {
                at++;
                return true;
            }
            return false;
        }

        private void space() {
            while (at < text.length() && text.charAt(at) <= ' ') at++;
        }

        private IllegalArgumentException wrong() {
            return new IllegalArgumentException("Not JSON, at " + at);
        }
    }
}
