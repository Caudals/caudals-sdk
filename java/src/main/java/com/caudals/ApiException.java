package com.caudals;

import java.util.Map;

/** An answer of the API that is not a success, or no answer at all, which has status 0. */
public final class ApiException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    private final int status;
    private final String code;
    private final String requestId;

    ApiException(int status, String code, String message, String requestId, Throwable cause) {
        super((status == 0 ? "" : status + " ") + code + ": " + message + (requestId == null ? "" : " (request " + requestId + ")"), cause);
        this.status = status;
        this.code = code;
        this.requestId = requestId;
    }

    static ApiException of(int status, byte[] body, String requestId) {
        String code = "http_" + status;
        String message = "The call failed.";
        try {
            Object error = ((Map<?, ?>) Json.read(body)).get("error");
            Object theirs = ((Map<?, ?>) error).get("code");
            Object says = ((Map<?, ?>) error).get("message");
            code = theirs == null ? code : theirs.toString();
            message = says == null ? message : says.toString();
        } catch (RuntimeException notOurs) {
            // An answer of something in the middle, such as a proxy.
        }
        return new ApiException(status, code, message, requestId, null);
    }

    /** The HTTP status, or 0 when there was no answer. */
    public int status() {
        return status;
    }

    /** What went wrong, as a word: not_found, rate_limited. */
    public String code() {
        return code;
    }

    /** Finds the call in the logs of Caudals. May be null. */
    public String requestId() {
        return requestId;
    }
}
