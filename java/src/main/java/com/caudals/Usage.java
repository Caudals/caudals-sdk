package com.caudals;

import java.util.LinkedHashMap;
import java.util.Map;

/** The tokens of a call to a model. Without a cost, Caudals works it out from its prices. */
public final class Usage {
    final Map<String, Object> fields = new LinkedHashMap<>();

    private Usage() {}

    /** The tokens that went in and came out. */
    public static Usage of(long input, long output) {
        Usage usage = new Usage();
        usage.fields.put("input_tokens", input);
        usage.fields.put("output_tokens", output);
        return usage;
    }

    /** How many of the tokens that went in were read from a cache. */
    public Usage cached(long tokens) {
        fields.put("cached_input_tokens", tokens);
        return this;
    }

    /** How many of the tokens that came out were reasoning. */
    public Usage reasoning(long tokens) {
        fields.put("reasoning_tokens", tokens);
        return this;
    }

    /** What the call cost, in dollars. */
    public Usage cost(double usd) {
        fields.put("cost_usd", usd);
        return this;
    }
}
