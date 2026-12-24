import { safeLog } from "../logger.js";

export interface StreamHandlers {
  onChunk(chunk: unknown): void;
  onEnd(): void;
  onError(error: unknown): void;
}

function safely(fn: () => void): void {
  try {
    fn();
  } catch (err) {
    safeLog("debug", "a stream observer threw", err);
  }
}

/** Wraps an async iterator so each chunk, the end and errors are reported. The chunks pass through unchanged. */
export function observeIterator(it: AsyncIterator<unknown>, handlers: StreamHandlers): AsyncIterator<unknown> & AsyncIterable<unknown> {
  let finished = false;
  const finish = (error?: unknown, failed = false) => {
    if (finished) return;
    finished = true;
    safely(() => (failed ? handlers.onError(error) : handlers.onEnd()));
  };
  const wrapper: AsyncIterator<unknown> & AsyncIterable<unknown> = {
    async next(...args: [] | [unknown]) {
      let result: IteratorResult<unknown>;
      try {
        result = await it.next(...args);
      } catch (err) {
        finish(err, true);
        throw err;
      }
      if (result.done) finish();
      else safely(() => handlers.onChunk(result.value));
      return result;
    },
    async return(value?: unknown) {
      // The application stopped reading early: record what arrived.
      finish();
      if (typeof it.return === "function") return it.return(value);
      return { done: true, value };
    },
    async throw(error?: unknown) {
      finish(error, true);
      if (typeof it.throw === "function") return it.throw(error);
      throw error;
    },
    [Symbol.asyncIterator]() {
      return wrapper;
    },
  };
  return wrapper;
}

/**
 * Observes a provider SDK stream in place, keeping the object the application
 * gets. Stainless streams (OpenAI, Anthropic) read chunks through their own
 * `iterator` property, which `tee()`, `toReadableStream()` and the SDK's
 * helpers also use; some streams also carry an own `Symbol.asyncIterator`
 * that bypasses it (openai's chat chunk normalizer, Anthropic's tracing).
 * Both are wrapped, and only the first iterator made is observed, so a read
 * that goes through both is counted once.
 */
export function observeStream(stream: unknown, handlers: StreamHandlers): boolean {
  if (!stream || typeof stream !== "object") return false;
  const s = stream as Record<string | symbol, unknown>;
  let claimed = false;
  const wrap = (original: (...a: unknown[]) => AsyncIterator<unknown>) =>
    function (this: unknown, ...a: unknown[]): AsyncIterator<unknown> {
      if (claimed) return original.apply(this, a);
      claimed = true;
      let source: AsyncIterator<unknown>;
      try {
        source = original.apply(this, a);
      } catch (err) {
        safely(() => handlers.onError(err));
        throw err;
      }
      return observeIterator(source, handlers);
    };
  const own = (key: string | symbol) => Object.prototype.hasOwnProperty.call(s, key) && typeof s[key] === "function";
  let observed = false;
  if (own("iterator")) {
    s.iterator = wrap(s.iterator as (...a: unknown[]) => AsyncIterator<unknown>);
    observed = true;
  }
  if (own(Symbol.asyncIterator) || (!observed && typeof s[Symbol.asyncIterator] === "function")) {
    const original = s[Symbol.asyncIterator] as (...a: unknown[]) => AsyncIterator<unknown>;
    Object.defineProperty(s, Symbol.asyncIterator, { value: wrap(original), configurable: true, writable: true });
    observed = true;
  }
  return observed;
}
