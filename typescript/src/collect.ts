import { contentText } from "./serialize.js";
import { isRecord } from "./usage.js";

/** Text kept from one stream. What the trace holds is cut to 256 KB; server-sent events carry more than their text. */
const MAX_TEXT = 1024 * 1024;
const MAX_ITEMS = 1000;

/** The types of the parts of an AI SDK stream, which are not steps of the application. */
const AI_PART =
  /^(start|finish|abort|error|raw|file|source|object|custom|(start|finish)-step|step-(start|finish)|(text|reasoning)(-(start|delta|end|part-finish|signature|file))?|source-\w+|tool-[a-z-]+|model-call-[a-z-]+|message-metadata)$/;
const ANTHROPIC_EVENT = /^(message_(start|delta|stop)|content_block_(start|delta|stop)|ping)$/;

export interface CollectedCall {
  id?: string;
  name: string;
  arguments?: unknown;
  result?: unknown;
}

/** Puts together what a stream says as its chunks go by: its text, or the chunks themselves when they are no text. */
export class Collector {
  /** Every tool called and the usage, from an AI SDK stream. */
  readonly calls: CollectedCall[] = [];
  usage?: unknown;
  /** An AI SDK stream does not break when the model fails: it says so in one of its parts. */
  error?: unknown;
  /** An AI SDK stream has said everything: only its closing is left. */
  finished = false;

  private text = "";
  private readonly items: unknown[] = [];
  private strings = true;
  /** Some chunk is neither text nor an event of a model. */
  private other = false;
  private ai = false;
  private stepCalls: CollectedCall[] = [];
  private object?: unknown;
  private bytes = 0;
  private decoder?: InstanceType<typeof TextDecoder> | null;

  add(chunk: unknown): void {
    if (typeof chunk === "string") {
      this.say(chunk);
    } else if (chunk instanceof Uint8Array) {
      this.decode(chunk);
      return;
    } else {
      this.strings = false;
      const value = isRecord(chunk) && isRecord(chunk.part) && typeof chunk.part.type === "string" ? chunk.part : chunk;
      const text = this.read(value);
      if (text === undefined) this.other = true;
      else this.say(text);
    }
    if (this.items.length < MAX_ITEMS) this.items.push(chunk);
  }

  /** The whole text, or undefined when the chunks are something else. */
  textOutput(): string | undefined {
    return this.other || this.decoder === null ? undefined : this.text;
  }

  /** The chunks as they came: one text when they are all texts, else the first thousand. */
  chunks(): unknown {
    return this.strings && this.items.length > 0 ? this.text : this.items;
  }

  output(): unknown {
    if (this.object !== undefined) return this.object;
    if (this.decoder === null) return `[${this.bytes} bytes]`;
    const text = this.textOutput();
    if (text) return text;
    if (this.ai && !this.other) {
      return this.stepCalls.length > 0
        ? { role: "assistant", content: null, tool_calls: this.stepCalls.map(({ id, name, arguments: args }) => ({ id, name, arguments: args })) }
        : undefined;
    }
    return this.bytes > 0 ? text : this.chunks();
  }

  private say(text: string): void {
    if (this.text.length < MAX_TEXT) this.text += text.slice(0, MAX_TEXT - this.text.length);
  }

  private decode(chunk: Uint8Array): void {
    this.bytes += chunk.byteLength;
    if (this.decoder === null) return;
    this.decoder ??= new TextDecoder("utf-8", { fatal: true });
    try {
      this.say(this.decoder.decode(chunk, { stream: true }));
    } catch {
      this.decoder = null; // Not text.
      this.text = "";
    }
  }

  /** The text a model's chunk adds, which may be none, or undefined when it is no such chunk. */
  private read(chunk: unknown): string | undefined {
    if (!isRecord(chunk)) return undefined;
    if (Array.isArray(chunk.choices)) {
      const choice = chunk.choices[0] as Record<string, unknown> | undefined;
      const delta = isRecord(choice?.delta) ? choice.delta : undefined;
      return contentText(delta?.content) ?? contentText(choice?.text) ?? "";
    }
    if (typeof chunk.getType === "function" || typeof chunk._getType === "function") return contentText(chunk.content) ?? "";
    const { type } = chunk;
    if (typeof type !== "string") return undefined;
    if (type === "response.output_text.delta") return typeof chunk.delta === "string" ? chunk.delta : "";
    if (type.startsWith("response.")) return "";
    if (ANTHROPIC_EVENT.test(type)) return isRecord(chunk.delta) && typeof chunk.delta.text === "string" ? chunk.delta.text : "";
    if (!AI_PART.test(type)) return undefined;
    return this.readAiPart(type, chunk);
  }

  private readAiPart(type: string, part: Record<string, unknown>): string {
    this.ai = true;
    if (type === "text-delta" || type === "text") {
      const text = part.text ?? part.delta ?? part.textDelta;
      return typeof text === "string" ? text : "";
    }
    if (type === "start-step" || type === "step-start") {
      // The answer is what the last step says, as in the `text` of the AI SDK.
      this.text = "";
      this.stepCalls = [];
    } else if (type === "tool-call" || type === "tool-input-available") {
      const call: CollectedCall = { name: String(part.toolName ?? "tool"), arguments: part.input ?? part.args };
      if (typeof part.toolCallId === "string") call.id = part.toolCallId;
      this.stepCalls.push(call);
      if (this.calls.length < MAX_ITEMS) this.calls.push(call);
    } else if (type === "tool-result" || type === "tool-output-available") {
      const call = this.calls.find((c) => c.id !== undefined && c.id === part.toolCallId);
      if (call && !part.preliminary) call.result = part.output ?? part.result;
    } else if (type === "object") {
      this.object = part.object;
    } else if (type === "finish") {
      this.usage = part.totalUsage ?? part.usage;
      this.finished = true;
    } else if (type === "error") {
      this.error = part.error ?? part.errorText ?? "error";
    }
    return "";
  }
}

/** What server-sent events say: the text of a model's answer when they carry one, else the events as they came. */
export function readEvents(raw: string): { output: unknown; error?: unknown } {
  const inner = new Collector();
  let read = 0;
  for (const line of raw.split(/\r?\n/)) {
    if (!line.startsWith("data:")) continue;
    const data = line.slice(5).trim();
    if (!data || data === "[DONE]") continue;
    try {
      inner.add(JSON.parse(data));
      read++;
    } catch {
      return { output: raw };
    }
  }
  const output = read > 0 ? inner.output() : undefined;
  return { output: output === undefined || Array.isArray(output) ? raw : output, error: inner.error };
}
