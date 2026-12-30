/**
 * Results that are still going when a function returns them: streams, HTTP
 * responses, generators, and what the AI SDK gives for a streamed answer. The
 * application keeps the very object the function returned, and the trace reads
 * along when the application does: nothing here reads a stream on its own,
 * locks it or copies it.
 */
import { Collector, readEvents } from "./collect.js";
import { has, isAiResult, isHttpResponse, isIterator, isModelStream, isNodeReadable, isStream, type Loose } from "./kinds.js";
import { safeLog } from "./logger.js";
import { onExit } from "./state.js";
import { isRecord } from "./usage.js";

type Method = (...args: unknown[]) => unknown;
type Step = { done: boolean; value?: unknown };

/** How a live result ended. */
export interface Settled {
  /** The text of the answer, or the chunks when they are no text. */
  output?: unknown;
  /** The chunks as they came. */
  chunks?: unknown;
  error?: unknown;
  usage?: unknown;
}

export type OnSettled = (result: Settled) => void;

const MAX_OPEN = 10_000;

/** What is known of a live result. It never points to the result, so that one nobody reads can be collected. */
class Recording {
  readonly collector = new Collector();
  /** The application may have the answer before the stream closes, and send its traces right then. */
  endsWithAnswer = false;
  /** Turns what was collected into the output. */
  finish: (collector: Collector) => Settled = (c) => ({ output: c.output(), chunks: c.chunks(), usage: c.usage, error: c.error });
  private settled = false;

  constructor(private readonly onSettled: OnSettled) {
    // A set keeps its order: the first one is the oldest.
    if (open.size >= MAX_OPEN) open.values().next().value?.settle();
    open.add(this);
  }

  add(chunk: unknown): void {
    if (this.settled) return;
    safely(() => this.collector.add(chunk));
    if (this.endsWithAnswer && this.collector.finished) this.settle();
  }

  settle(error?: unknown): void {
    if (this.settled) return;
    this.settled = true;
    open.delete(this);
    safely(() => {
      const result = this.finish(this.collector);
      this.onSettled(error === undefined ? result : { ...result, error });
    });
  }
}

const open = new Set<Recording>();
// The process is ending, or the SDK stops: what a stream said until now is what there is.
onExit(() => {
  for (const recording of [...open]) recording.settle();
});

/**
 * What the observed object holds to report on itself. When the application
 * drops the object without reading it to the end, this goes with it, and the
 * recording ends with what was read.
 */
class Watcher {
  constructor(readonly recording: Recording) {
    dropped?.register(this, recording);
  }
}

const dropped = typeof FinalizationRegistry === "undefined" ? undefined : new FinalizationRegistry<Recording>((recording) => recording.settle());

function safely(fn: () => void): void {
  try {
    fn();
  } catch (err) {
    safeLog("debug", "could not observe a result", err);
  }
}

/**
 * Observes a live result in place and tells how it ended, once. `run` wraps
 * each step of a generator. Never throws; `value` must be live.
 */
export function observeLive(value: unknown, onSettled: OnSettled, run: <T>(fn: () => T) => T): void {
  const target = value as Loose;
  const recording = new Recording(onSettled);
  try {
    const watcher = new Watcher(recording);
    if (!observe(target, watcher, run)) recording.settle();
  } catch (err) {
    safeLog("debug", "could not observe a result", err);
    recording.settle();
  }
}

function observe(target: Loose, watcher: Watcher, run: <T>(fn: () => T) => T): boolean {
  const { recording } = watcher;
  if (isAiResult(target)) {
    recording.endsWithAnswer = true;
    // Every way to read the answer goes through this stream.
    return isRecord(target.baseStream) && isStream(target.baseStream) && observeReadable(target.baseStream, watcher);
  }
  if (isHttpResponse(target)) {
    const type = String(target.headers.get?.("content-type") ?? "");
    const status = target.status as number;
    recording.finish = (collector) => httpOutput(collector, type, status);
    return !target.bodyUsed && observeBody(target, watcher, new Copies());
  }
  if (isStream(target)) return observeReadable(target, watcher);
  if (isNodeReadable(target)) return observeNodeReadable(target, watcher);
  if (isModelStream(target)) return observeModelStream(target, watcher);
  if (isIterator(target)) return observeIterator(target, watcher, run);
  return observeIterable(target, watcher, run);
}

function observeBody(response: Loose, watcher: Watcher, copies: Copies): boolean {
  const { body } = response;
  if (!isRecord(body) || !isStream(body) || !observeReadable(body, watcher, copies)) return false;
  if (copies.observed.has(response)) return true;
  copies.observed.add(response);
  const clone = response.clone as Method;
  replace(response, "clone", () => {
    const copy = clone.call(response) as Loose;
    // Some runtimes copy the body without calling its `tee()`, and both responses have a new one.
    observeBody(response, watcher, copies);
    observeBody(copy, watcher, copies);
    return copy;
  });
  return true;
}

function httpOutput(collector: Collector, type: string, status: number): Settled {
  const body = collector.output();
  if (Array.isArray(body) || body === undefined) return { output: { status } };
  if (typeof body !== "string") return { output: body };
  if (/\bjson\b/i.test(type)) {
    try {
      return { output: JSON.parse(body) };
    } catch {
      return { output: body };
    }
  }
  return /event-stream/i.test(type) ? readEvents(body) : { output: body };
}

/** Replaces a method of one object, not of its class. */
function replace(target: object, name: string | symbol, method: Method): void {
  Object.defineProperty(target, name, { value: method, configurable: true, writable: true, enumerable: false });
}

// ---------------------------------------------------------------------------
// Web streams
// ---------------------------------------------------------------------------

/** The iterators put in place here: a stream may go through several traced functions. */
const iterators = new WeakSet<object>();

/** The copies that `tee()` makes of a stream. Each chunk counts once, whichever copy is read first. */
class Copies {
  seen = 0;
  reading = 0;
  cancelled = 0;
  /** What this recording already observes: nothing counts twice. */
  readonly observed = new WeakSet<object>();
}

class StreamObserver {
  private started = false;

  constructor(
    readonly watcher: Watcher,
    readonly copies: Copies,
    /** The chunks read before this one: a copy of a stream starts where the stream was. */
    private position: number,
  ) {}

  start(): void {
    if (this.started) return;
    this.started = true;
    this.copies.reading++;
  }

  chunk(value: unknown): void {
    this.start();
    if (++this.position <= this.copies.seen) return;
    this.copies.seen = this.position;
    this.watcher.recording.add(value);
  }

  /** The copies go on from here in place of this one. */
  handOver(): number {
    if (this.started) this.copies.reading--;
    this.started = false;
    return this.position;
  }

  end(error?: unknown): void {
    this.watcher.recording.settle(error);
  }

  cancel(): void {
    this.start();
    // Another copy may still be read to the end.
    if (++this.copies.cancelled >= this.copies.reading) this.end();
  }
}

/** What a reader reads, as a stream. It reads nothing ahead. */
function streamOf(reader: Loose): ReadableStream<unknown> {
  return new ReadableStream<unknown>(
    {
      async pull(controller) {
        const step = (await (reader.read as Method).call(reader)) as Step;
        if (step.done) controller.close();
        else controller.enqueue(step.value);
      },
      async cancel(reason) {
        await (reader.cancel as Method).call(reader, reason);
      },
    },
    { highWaterMark: 0 },
  );
}

function observeReadable(stream: Loose, watcher: Watcher, copies = new Copies(), from = 0): boolean {
  if (copies.observed.has(stream)) return true;
  if (stream.locked) return false;
  copies.observed.add(stream);
  const observer = new StreamObserver(watcher, copies, from);
  const original = {
    getReader: stream.getReader as Method,
    tee: stream.tee as Method,
    pipeTo: stream.pipeTo as Method,
    pipeThrough: stream.pipeThrough as Method,
    cancel: stream.cancel as Method,
    values: stream.values as Method | undefined,
    iterate: stream[Symbol.asyncIterator] as Method | undefined,
  };

  /** A reader of the stream that reports what it reads. */
  const reportingReader = (args: unknown[] = []): Loose => {
    const reader = original.getReader.apply(stream, args) as Loose;
    const read = reader.read as Method;
    const cancel = reader.cancel as Method;
    replace(reader, "read", (...a) => {
      const step = read.apply(reader, a) as Promise<Step>;
      step.then(
        (s) => (s.done ? observer.end() : observer.chunk(s.value)),
        // A reader that let go of the stream did not fail.
        (err: unknown) => (stream.locked ? observer.end(err ?? new Error("the stream failed")) : undefined),
      );
      return step;
    });
    replace(reader, "cancel", (...a) => {
      observer.cancel();
      return cancel.apply(reader, a);
    });
    return reader;
  };

  replace(stream, "getReader", (...args) => {
    const reader = reportingReader(args);
    if (typeof ReadableStreamDefaultReader === "undefined" || !(reader instanceof ReadableStreamDefaultReader)) return reader;
    // Newer versions of Node read a reader without calling its `read()`, as `Readable.fromWeb` does.
    // This one answers them too, and does all the rest as the reader of the stream.
    const outer = streamOf(reader).getReader() as unknown as Loose;
    for (const name of ["read", "cancel", "releaseLock"] as const) {
      replace(outer, name, (...a) => (reader[name] as Method).apply(reader, a));
    }
    Object.defineProperty(outer, "closed", { get: () => reader.closed, configurable: true });
    return outer;
  });
  replace(stream, "tee", () => {
    const parts = original.tee.call(stream) as Loose[];
    const position = observer.handOver();
    for (const part of parts) observeReadable(part, watcher, copies, position);
    return parts;
  });
  // The application goes on with the stream after such a pipe, so it goes as it is.
  const goesOn = (options: unknown) => stream.locked || (isRecord(options) && options.preventCancel === true);
  replace(stream, "pipeTo", (...args) =>
    goesOn(args[1]) ? original.pipeTo.apply(stream, args) : streamOf(reportingReader()).pipeTo(...(args as [WritableStream])),
  );
  replace(stream, "pipeThrough", (...args) =>
    goesOn(args[1]) ? original.pipeThrough.apply(stream, args) : streamOf(reportingReader()).pipeThrough(...(args as [TransformStream])),
  );
  replace(stream, "cancel", (...args) => {
    if (!stream.locked) observer.cancel();
    return original.cancel.apply(stream, args);
  });
  // A stream with an iterator of its own reads through `getReader`.
  if (original.iterate && (iterators.has(original.iterate) || (typeof ReadableStream !== "undefined" && original.iterate === (ReadableStream.prototype as Loose)[Symbol.asyncIterator]))) {
    const iterate = (...args: unknown[]) => {
      const iterator = (original.values ?? (original.iterate as Method)).apply(stream, args) as Loose;
      observeSteps(iterator, {
        chunk: (v) => observer.chunk(v),
        end: (err) => observer.end(err),
        stop: () => observer.cancel(),
      });
      return iterator;
    };
    iterators.add(iterate);
    if (original.values) replace(stream, "values", iterate);
    replace(stream, Symbol.asyncIterator, iterate);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Iterators
// ---------------------------------------------------------------------------

interface Steps {
  chunk(value: unknown): void;
  end(error?: unknown): void;
  /** The application stopped before the end. */
  stop(): void;
  run?: <T>(fn: () => T) => T;
}

/** Reports the steps of an iterator, sync or async. */
function observeSteps(iterator: Loose, steps: Steps): void {
  const run = steps.run ?? ((fn) => fn());
  for (const name of ["next", "return", "throw"] as const) {
    const original = iterator[name] as Method | undefined;
    if (typeof original !== "function") continue;
    const settle = (step: unknown) => {
      if (!isRecord(step)) return;
      if (!step.done) steps.chunk(step.value);
      else if (name === "return") steps.stop();
      else steps.end();
    };
    replace(iterator, name, (...args) => {
      let step: unknown;
      try {
        step = run(() => original.apply(iterator, args));
      } catch (err) {
        steps.end(err ?? new Error("unknown error"));
        throw err;
      }
      if (isRecord(step) && typeof step.then === "function") {
        (step as unknown as Promise<unknown>).then(settle, (err: unknown) => steps.end(err ?? new Error("rejected")));
      } else {
        settle(step);
      }
      return step;
    });
  }
}

function stepsOf(watcher: Watcher, run: <T>(fn: () => T) => T): Steps {
  return { chunk: (v) => watcher.recording.add(v), end: (err) => watcher.recording.settle(err), stop: () => watcher.recording.settle(), run };
}

function observeIterator(iterator: Loose, watcher: Watcher, run: <T>(fn: () => T) => T): boolean {
  observeSteps(iterator, stepsOf(watcher, run));
  return true;
}

function observeIterable(iterable: Loose, watcher: Watcher, run: <T>(fn: () => T) => T): boolean {
  let claimed = false;
  const wrap = (original: Method): Method =>
    function (this: unknown, ...args) {
      // The streams of OpenAI and Anthropic read one of their iterators through the other: the first one counts.
      const first = !claimed;
      claimed = true;
      const iterator = original.apply(this ?? iterable, args) as Loose;
      if (first) observeSteps(iterator, stepsOf(watcher, run));
      return iterator;
    };
  // `tee()` and `toReadableStream()` of those streams read this one.
  if (Object.prototype.hasOwnProperty.call(iterable, "iterator") && has(iterable, "iterator")) iterable.iterator = wrap(iterable.iterator as Method);
  replace(iterable, Symbol.asyncIterator, wrap(iterable[Symbol.asyncIterator] as Method));
  return true;
}

// ---------------------------------------------------------------------------
// Emitters
// ---------------------------------------------------------------------------

function observeNodeReadable(stream: Loose, watcher: Watcher): boolean {
  if (stream.destroyed || stream.readableEnded) return false;
  const emit = stream.emit as Method;
  // However it is read, a stream of Node announces each chunk. Listening for them would start it.
  replace(stream, "emit", (...args) => {
    const [event, value] = args;
    if (event === "data") watcher.recording.add(value);
    else if (event === "error") watcher.recording.settle(value ?? new Error("the stream failed"));
    else if (event === "end" || event === "close") watcher.recording.settle();
    return emit.apply(stream, args);
  });
  return true;
}

function observeModelStream(stream: Loose, watcher: Watcher): boolean {
  if (stream.ended) return false;
  let first = true;
  const say = (delta: unknown, soFar: unknown) => {
    watcher.recording.add(first && typeof soFar === "string" ? soFar : delta);
    first = false;
  };
  if (has(stream, "finalResponse")) stream.on("response.output_text.delta", (event: Loose) => say(event?.delta, undefined));
  else stream.on(has(stream, "finalMessage") ? "text" : "content", say);
  // Not "error": a listener there would hide from the application that nobody handles it.
  stream.on("end", () => watcher.recording.settle(stream.errored || stream.aborted ? new Error(stream.aborted ? "aborted" : "the stream failed") : undefined));
  return true;
}
