package com.caudals;

import java.util.Locale;

/** The kind of a step. */
public enum Kind {
    /** A call to a model. */
    LLM,
    /** A call to a tool. */
    TOOL,
    /** A search in your documents. */
    RETRIEVAL,
    /** Everything one of your agents does. */
    AGENT,
    /** An agent passes the conversation to another. */
    HANDOFF,
    /** A check of what goes in or out. */
    GUARDRAIL,
    /** A call to a model that makes embeddings. */
    EMBEDDING,
    /** Putting what a search found in order. */
    RERANK,
    /** Several steps that go together. */
    CHAIN,
    /** Any other step. */
    FUNCTION,
    /** Something that happened at a moment. */
    EVENT;

    @Override
    public String toString() {
        return name().toLowerCase(Locale.ROOT);
    }
}
