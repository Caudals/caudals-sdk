package com.caudals;

import java.util.LinkedHashMap;
import java.util.Map;

/** What somebody thinks of an answer. */
public final class Feedback {
    final Map<String, Object> fields = new LinkedHashMap<>();

    /** Empty feedback. Say something with the other methods. */
    public Feedback() {}

    /** 1 for a thumbs up and 0 for a thumbs down. */
    public static Feedback of(double score) {
        Feedback feedback = new Feedback();
        feedback.fields.put("score", score);
        return feedback;
    }

    /** What they wrote. */
    public Feedback comment(String text) {
        return with("comment", text);
    }

    /** What the answer should have been. */
    public Feedback correction(String text) {
        return with("correction", text);
    }

    /** A label, when the feedback has categories. */
    public Feedback value(String label) {
        return with("value", label);
    }

    /** What is rated. "rating" when you do not say it. */
    public Feedback name(String name) {
        return with("name", name);
    }

    /** Who gave it. */
    public Feedback user(String id) {
        return with("user_id", id);
    }

    /** The step it is about. */
    public Feedback span(String id) {
        return with("span_id", id);
    }

    /** end_user, member or code. */
    public Feedback source(String source) {
        return with("source", source);
    }

    /** Your id for it. The same id again changes the same feedback. */
    public Feedback id(String id) {
        return with("id", id);
    }

    private Feedback with(String key, String value) {
        fields.put(key, value);
        return this;
    }
}
