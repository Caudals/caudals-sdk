/**
 * Fake provider SDK modules shaped like `openai` and `@anthropic-ai/sdk`:
 * resource classes whose `create` returns a Stainless-style `APIPromise`, and
 * streams that read chunks through their own `iterator` property.
 */

type AnyRecord = Record<string, unknown>;
type Props = { raw: unknown };

/** Like the Stainless `APIPromise`: parses lazily, and `asResponse()` reads only the raw response. */
export class FakeAPIPromise<T> extends Promise<T> {
  responsePromise: Promise<Props>;
  parseResponse: (client: unknown, props: Props) => Promise<T>;
  private parsed: Promise<T> | undefined;

  constructor(responsePromise: Promise<Props>, parseResponse: (client: unknown, props: Props) => Promise<T>) {
    super((resolve) => resolve(null as unknown as T));
    this.responsePromise = responsePromise;
    this.parseResponse = parseResponse;
  }

  static override get [Symbol.species](): PromiseConstructor {
    return Promise;
  }

  asResponse(): Promise<unknown> {
    return this.responsePromise.then((p) => p.raw);
  }

  private parse(): Promise<T> {
    if (!this.parsed) this.parsed = this.responsePromise.then((props) => this.parseResponse(undefined, props));
    return this.parsed;
  }

  override then<R1 = T, R2 = never>(
    onfulfilled?: ((value: T) => R1 | PromiseLike<R1>) | null,
    onrejected?: ((reason: unknown) => R2 | PromiseLike<R2>) | null,
  ): Promise<R1 | R2> {
    return this.parse().then(onfulfilled, onrejected);
  }
}

/** Like the Stainless `Stream`: `[Symbol.asyncIterator]` goes through the own `iterator` property. */
export class FakeStream {
  iterator: () => AsyncIterator<unknown>;

  constructor(chunks: unknown[], failAfter?: number) {
    this.iterator = async function* () {
      let i = 0;
      for (const chunk of chunks) {
        if (failAfter !== undefined && i === failAfter) throw new Error("connection reset");
        i += 1;
        yield chunk;
      }
    };
  }

  [Symbol.asyncIterator](): AsyncIterator<unknown> {
    return this.iterator();
  }
}

export interface Reply {
  /** The parsed body, or a stream's chunks when the request asks for `stream: true`. */
  value?: unknown;
  chunks?: unknown[];
  error?: Error;
  failAfter?: number;
  /**
   * Gives the stream an own `Symbol.asyncIterator`, as openai's chat chunk normalizer does: one that
   * reads the chunks itself ("bypass") or through the prototype's `this.iterator()` ("prototype").
   */
  ownIterator?: "bypass" | "prototype";
  /** Runs while the call is in flight, inside its context. */
  during?: () => void;
}

function respond(body: AnyRecord, reply: Reply, calls: AnyRecord[]): FakeAPIPromise<unknown> {
  calls.push(body);
  reply.during?.();
  const responsePromise = reply.error ? Promise.reject(reply.error) : Promise.resolve({ raw: { status: 200 } });
  return new FakeAPIPromise(responsePromise, async () => {
    if (body.stream !== true) return reply.value;
    const stream = new FakeStream(reply.chunks ?? [], reply.failAfter);
    if (reply.ownIterator) {
      const direct = new FakeStream(reply.chunks ?? [], reply.failAfter).iterator;
      const viaPrototype = () => FakeStream.prototype[Symbol.asyncIterator].call(stream);
      Object.defineProperty(stream, Symbol.asyncIterator, {
        value: reply.ownIterator === "bypass" ? direct : viaPrototype,
        configurable: true,
        writable: true,
      });
    }
    return stream;
  });
}

/** A fresh fake `openai` module. Each call returns new classes, so patches do not leak between tests. */
export function fakeOpenAIModule(replies: { chat?: Reply; responses?: Reply; embeddings?: Reply }) {
  const calls: AnyRecord[] = [];
  class Completions {
    constructor(readonly _client: OpenAI) {}
    create(body: AnyRecord) {
      return respond(body, replies.chat ?? {}, calls);
    }
  }
  class Responses {
    constructor(readonly _client: OpenAI) {}
    create(body: AnyRecord) {
      return respond(body, replies.responses ?? {}, calls);
    }
  }
  class Embeddings {
    constructor(readonly _client: OpenAI) {}
    create(body: AnyRecord) {
      return respond(body, replies.embeddings ?? {}, calls);
    }
  }
  class OpenAI {
    baseURL: string;
    chat: { completions: Completions };
    responses: Responses;
    embeddings: Embeddings;
    constructor(options: { apiKey?: string; baseURL?: string } = {}) {
      this.baseURL = options.baseURL ?? "https://api.openai.com/v1";
      this.chat = { completions: new Completions(this) };
      this.responses = new Responses(this);
      this.embeddings = new Embeddings(this);
    }
  }
  return { module: { OpenAI, default: OpenAI }, OpenAI, calls };
}

/** A fresh fake `@anthropic-ai/sdk` module. */
export function fakeAnthropicModule(reply: Reply) {
  const calls: AnyRecord[] = [];
  class Messages {
    constructor(readonly _client: Anthropic) {}
    create(body: AnyRecord) {
      return respond(body, reply, calls);
    }
  }
  class BetaMessages extends Messages {}
  class Anthropic {
    baseURL: string;
    messages: Messages;
    beta: { messages: BetaMessages };
    constructor(options: { apiKey?: string; baseURL?: string } = {}) {
      this.baseURL = options.baseURL ?? "https://api.anthropic.com";
      this.messages = new Messages(this);
      this.beta = { messages: new BetaMessages(this) };
    }
  }
  return { module: { Anthropic, default: Anthropic }, Anthropic, calls };
}

export const CHAT_COMPLETION = {
  id: "chatcmpl-1",
  object: "chat.completion",
  model: "gpt-5-mini-2026-08-07",
  choices: [
    {
      index: 0,
      finish_reason: "stop",
      message: { role: "assistant", content: "Feeling dizzy when you stand up is common. Would you like a video consultation?" },
    },
  ],
  usage: { prompt_tokens: 812, completion_tokens: 164, prompt_tokens_details: { cached_tokens: 512 }, completion_tokens_details: { reasoning_tokens: 64 } },
};

export const CHAT_CHUNKS = [
  { id: "c", model: "gpt-5-mini-2026-08-07", choices: [{ index: 0, delta: { role: "assistant", content: "Feeling dizzy " } }] },
  { id: "c", model: "gpt-5-mini-2026-08-07", choices: [{ index: 0, delta: { content: "is common." } }] },
  {
    id: "c",
    model: "gpt-5-mini-2026-08-07",
    choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "call_1", function: { name: "book_", arguments: '{"day":' } }] } }],
  },
  { id: "c", model: "gpt-5-mini-2026-08-07", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { name: "consultation", arguments: '"monday"}' } }] } }] },
  { id: "c", model: "gpt-5-mini-2026-08-07", choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] },
  { id: "c", model: "gpt-5-mini-2026-08-07", choices: [], usage: { prompt_tokens: 40, completion_tokens: 12 } },
];

export const RESPONSE = {
  id: "resp_1",
  object: "response",
  status: "completed",
  model: "gpt-5-2026-08-07",
  output: [
    { type: "reasoning", id: "rs_1", summary: [] },
    { type: "message", role: "assistant", content: [{ type: "output_text", text: "A doctor can see you today." }] },
    { type: "function_call", call_id: "call_9", name: "lookup_slots", arguments: '{"day":"today"}' },
  ],
  usage: { input_tokens: 120, output_tokens: 30, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 10 } },
};

export const ANTHROPIC_MESSAGE = {
  id: "msg_1",
  type: "message",
  role: "assistant",
  model: "claude-sonnet-5-5",
  content: [{ type: "text", text: "Please call the emergency number now." }],
  stop_reason: "end_turn",
  usage: { input_tokens: 100, output_tokens: 20, cache_read_input_tokens: 400, cache_creation_input_tokens: 50 },
};

export const ANTHROPIC_EVENTS = [
  {
    type: "message_start",
    message: { id: "msg_2", type: "message", role: "assistant", model: "claude-sonnet-5-5", content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 30, output_tokens: 1 } },
  },
  { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Call the " } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "emergency number." } },
  { type: "content_block_start", index: 1, content_block: { type: "tool_use", id: "toolu_1", name: "page_doctor", input: {} } },
  { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '{"urgency":' } },
  { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '"high"}' } },
  { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 25 } },
  { type: "message_stop" },
];
