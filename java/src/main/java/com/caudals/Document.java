package com.caudals;

import java.util.LinkedHashMap;
import java.util.Map;

/** Something a search found. */
public final class Document {
    final Map<String, Object> fields = new LinkedHashMap<>();

    private Document() {}

    /** A document, or a piece of one, with your id for it. */
    public static Document of(String id, String content) {
        Document document = new Document();
        document.fields.put("id", id);
        document.fields.put("content", content);
        return document;
    }

    /** How well it matches. */
    public Document score(double score) {
        fields.put("score", score);
        return this;
    }

    /** Where it comes from, such as the name of the file. */
    public Document source(String source) {
        fields.put("source", source);
        return this;
    }

    /** Anything else about it. */
    public Document metadata(Map<String, ?> metadata) {
        fields.put("metadata", metadata);
        return this;
    }
}
