import { Readable } from "node:stream";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { flush, shutdown, span, trace } from "../src/index.js";
import { setupHarness } from "./helpers.js";

const h = setupHarness();
type Loose = any;

// A trace that breaks the application would show here.
const unhandled: unknown[] = [];
const note = (err: unknown) => void unhandled.push(err);
beforeAll(() => void process.on("unhandledRejection", note));
afterAll(() => {
  process.removeListener("unhandledRejection", note);
  expect(unhandled).toEqual([]);
});

const encoder = new TextEncoder();
function webStream(chunks: unknown[], failure?: unknown): ReadableStream<any> {
  let i = 0;
  return new ReadableStream(
    {
      pull(controller) {
        if (i < chunks.length) controller.enqueue(chunks[i++]);
        else if (failure) controller.error(failure);
        else controller.close();
      },
    },
    { highWaterMark: 0 },
  );
}

async function readAll(stream: AsyncIterable<unknown>): Promise<unknown[]> {
  const out: unknown[] = [];
  for await (const chunk of stream) out.push(chunk);
  return out;
}

async function lastTrace(): Promise<Record<string, unknown>> {
  await flush();
  const traces = h.sent("trace");
  expect(traces).toHaveLength(1);
  return traces[0];
}

describe("web streams", () => {
  const readers: Record<string, (s: ReadableStream<any>) => Promise<unknown>> = {
    "for await": (s) => readAll(s as unknown as AsyncIterable<unknown>).then((c) => c.join("")),
    getReader: async (s) => {
      const reader = s.getReader();
      let out = "";
      for (let step = await reader.read(); !step.done; step = await reader.read()) out += step.value;
      return out;
    },
    pipeTo: async (s) => {
      let out = "";
      await s.pipeTo(new WritableStream({ write: (c) => void (out += c) }));
      return out;
    },
    "pipeTo with preventClose": async (s) => {
      let out = "";
      await s.pipeTo(new WritableStream({ write: (c) => void (out += c) }), { preventClose: true });
      return out;
    },
    pipeThrough: (s) => readAll(s.pipeThrough(new TransformStream()) as unknown as AsyncIterable<unknown>).then((c) => c.join("")),
    "the first copy of tee": (s) => readAll(s.tee()[0] as unknown as AsyncIterable<unknown>).then((c) => c.join("")),
    "the second copy of tee": (s) => readAll(s.tee()[1] as unknown as AsyncIterable<unknown>).then((c) => c.join("")),
    "both copies of tee": async (s) => {
      const [a, b] = s.tee();
      const [one, two] = await Promise.all([a, b].map((part) => readAll(part as unknown as AsyncIterable<unknown>)));
      expect(two).toEqual(one);
      return one.join("");
    },
    "a copy of what is left": async (s) => {
      const reader = s.getReader();
      const first = (await reader.read()).value;
      reader.releaseLock();
      return first + (await readAll(s.tee()[0] as unknown as AsyncIterable<unknown>)).join("");
    },
    "new Response": (s) => new Response(s.pipeThrough(new TextEncoderStream())).text(),
    "Readable.fromWeb": (s) => readAll(Readable.fromWeb(s as Loose)).then((c) => c.join("")),
  };
  for (const [name, read] of Object.entries(readers)) {
    it(`records what ${name} reads, once`, async () => {
      h.setup();
      const source = webStream(["Feeling dizzy ", "is common."]);
      const got = await trace("answer", async () => source)();
      expect(got).toBe(source);
      expect(got).toBeInstanceOf(ReadableStream);
      expect(got.locked).toBe(false);
      await flush();
      expect(h.sent("trace")).toHaveLength(0);
      expect(await read(got)).toBe("Feeling dizzy is common.");
      expect(await lastTrace()).toMatchObject({ status: "ok", output: "Feeling dizzy is common." });
    });
  }

  it("gives a reader that works as the stream's own", async () => {
    h.setup();
    const stream = trace("answer", () => webStream(["one ", "two"]))();
    const reader = stream.getReader();
    expect(reader).toBeInstanceOf(ReadableStreamDefaultReader);
    expect(stream.locked).toBe(true);
    expect(() => stream.getReader()).toThrow(TypeError);
    await reader.read();
    reader.releaseLock();
    expect(stream.locked).toBe(false);
    await expect(reader.read()).rejects.toThrow(TypeError);
    const second = stream.getReader();
    const steps = await Promise.all([second.read(), second.read()]);
    expect(steps).toEqual([{ done: false, value: "two" }, { done: true, value: undefined }]);
    await second.closed;
    expect(await lastTrace()).toMatchObject({ status: "ok", output: "one two" });
  });

  it("ends when a Node stream made of it fails or is destroyed", async () => {
    h.setup();
    const failure = new RangeError("connection lost");
    await expect(readAll(Readable.fromWeb(trace("fail", () => webStream(["one "], failure))() as Loose))).rejects.toBe(failure);
    for await (const _ of Readable.fromWeb(trace("stop", () => webStream(["one ", "two"]))() as Loose)) break;
    await flush();
    const byName = Object.fromEntries(h.sent("trace").map((t) => [t.name, t]));
    expect(byName.fail).toMatchObject({ status: "error", output: "one ", error: { type: "RangeError" } });
    expect(byName.stop).toMatchObject({ status: "ok" });
    expect(String(byName.stop.output)).toMatch(/^one /);
  });

  for (const [name, read] of Object.entries(readers)) {
    it(`records what ${name} reads in each of the functions that return the stream`, async () => {
      h.setup();
      const inner = trace("inner", async () => webStream(["one ", "two"]));
      const outer = trace("outer", async () => inner());
      expect(await read(await outer())).toBe("one two");
      await flush();
      expect(h.sent().map((e) => [e.type, e.name, e.output]).sort()).toEqual([["span", "inner", "one two"], ["trace", "outer", "one two"]]);
    });
  }

  it("reads nothing on its own", async () => {
    h.setup();
    let pulled = 0;
    const stream = trace("answer", () => new ReadableStream({ pull: (c) => (pulled++, c.enqueue("x")) }, { highWaterMark: 0 }))();
    await new Promise((r) => setTimeout(r, 20));
    expect(pulled).toBe(0);
    await stream.cancel();
    await shutdown();
  });

  it("ends with what was read when the application stops, and with the error when the stream fails", async () => {
    h.setup();
    const stop = trace("stop", () => webStream(["one ", "two ", "three"]))();
    const reader = stop.getReader();
    await reader.read();
    await reader.cancel();
    const early = trace("early", () => webStream(["one ", "two"]))();
    for await (const chunk of early as unknown as AsyncIterable<unknown>) {
      expect(chunk).toBe("one ");
      break;
    }
    const failure = new RangeError("connection lost");
    await expect(readAll(trace("fail", () => webStream(["one "], failure))() as Loose)).rejects.toBe(failure);
    await expect(trace("pipe", () => webStream(["one "], failure))().pipeTo(new WritableStream())).rejects.toBe(failure);
    await flush();
    const byName = Object.fromEntries(h.sent("trace").map((t) => [t.name, t]));
    expect(byName.stop).toMatchObject({ status: "ok", output: "one " });
    expect(byName.early).toMatchObject({ status: "ok", output: "one " });
    for (const t of [byName.fail, byName.pipe]) expect(t).toMatchObject({ status: "error", output: "one ", error: { type: "RangeError", message: "connection lost" } });
  });

  it("decodes bytes split inside a letter, and counts the ones that are no text", async () => {
    h.setup();
    const bytes = encoder.encode("Mañana ☀");
    await readAll(trace("text", () => webStream([bytes.slice(0, 3), bytes.slice(3)]))() as Loose);
    await readAll(trace("image", () => webStream([new Uint8Array([0xff, 0xd8, 0xff, 0xe0]), new Uint8Array(10)]))() as Loose);
    await flush();
    expect(h.sent("trace").map((t) => t.output)).toEqual(["Mañana ☀", "[14 bytes]"]);
  });
});

describe("responses", () => {
  it("records a response in each of the functions that return it", async () => {
    h.setup();
    const reads: Array<(r: Response) => Promise<unknown>> = [(r) => r.text(), (r) => r.clone().text(), (r) => readAll(Readable.fromWeb(r.body as Loose))];
    for (const read of reads) await read(await trace("outer", async () => trace("inner", async () => new Response("hello"))())());
    await flush();
    expect(h.sent().map((e) => e.output)).toEqual(Array(6).fill("hello"));
  });

  it("gives back the response, unread, and records its body once it is read", async () => {
    h.setup();
    const cases: Array<[Response, (r: Response) => Promise<unknown>, unknown]> = [
      [new Response("Monday at 09:00"), (r) => r.text(), "Monday at 09:00"],
      [Response.json({ slot: "09:00" }), (r) => r.json(), { slot: "09:00" }],
      [new Response(webStream([encoder.encode("in "), encoder.encode("parts")])), (r) => r.arrayBuffer(), "in parts"],
      [new Response("copied"), (r) => r.clone().text(), "copied"],
      [new Response("kept"), (r) => (r.clone(), r.text()), "kept"],
      [new Response("all of them"), (r) => Promise.all([r.clone().clone().text(), r.clone().text(), r.text()]), "all of them"],
      [new Response(webStream([encoder.encode("piped")])), (r) => readAll(Readable.fromWeb(r.body as Loose)), "piped"],
      [new Response(null, { status: 204 }), async () => undefined, { status: 204 }],
      [
        new Response('data: {"type":"text-start","id":"1"}\n\ndata: {"type":"text-delta","id":"1","delta":"Hello"}\n\ndata: {"type":"text-delta","id":"1","delta":", Ana"}\n\ndata: [DONE]\n\n', {
          headers: { "Content-Type": "text/event-stream" },
        }),
        (r) => r.text(),
        "Hello, Ana",
      ],
      [new Response('data: {"seat":4}\n\n', { headers: { "Content-Type": "text/event-stream" } }), (r) => r.text(), 'data: {"seat":4}\n\n'],
    ];
    for (const [response, read] of cases) {
      const got = await trace("handler", async (_: Request) => response)(new Request("https://halvia.example/chat", { method: "POST", headers: { Authorization: "Bearer secret" } }));
      expect(got).toBe(response);
      expect(got.bodyUsed).toBe(false);
      await read(got);
    }
    await flush();
    const traces = h.sent("trace");
    expect(traces.map((t) => t.output)).toEqual(cases.map(([, , expected]) => expected));
    expect(traces[0].input).toEqual({ method: "POST", url: "https://halvia.example/chat" });
  });
});

describe("iterables", () => {
  const chunk = (content: string) => ({ id: "c", choices: [{ index: 0, delta: { content } }] });

  it("keeps the object and its methods, and records the text of the model's chunks", async () => {
    h.setup();
    class Stream {
      controller = new AbortController();
      async *[Symbol.asyncIterator]() {
        yield chunk("Hello");
        yield chunk(", Ana");
        yield { id: "c", choices: [], usage: { prompt_tokens: 3 } };
      }
    }
    const stream = new Stream();
    const got = await trace("answer", async () => stream)();
    expect(got).toBe(stream);
    expect(await readAll(got)).toHaveLength(3);
    expect(await lastTrace()).toMatchObject({ output: "Hello, Ana" });
  });

  it("observes a promise of a generator, and keeps its steps inside the trace", async () => {
    h.setup();
    async function* parts() {
      yield span({ name: "step" }, () => "Hello");
      yield ", Ana";
    }
    const gen = parts();
    const got = await trace("answer", async () => gen)();
    expect(got).toBe(gen);
    expect(await readAll(got)).toEqual(["Hello", ", Ana"]);
    const t = await lastTrace();
    expect(t.output).toBe("Hello, Ana");
    expect(h.sent("span")).toMatchObject([{ name: "step", trace_id: t.id }]);
  });

  it("keeps the whole text of a long answer", async () => {
    h.setup();
    for await (const token of trace("answer", async function* () {
      for (let i = 0; i < 3000; i++) yield `${i} `;
    })()) void token;
    const { output } = await lastTrace();
    expect(String(output).endsWith("2998 2999 ")).toBe(true);
  });

  it("gives mapOutput the chunks of a generator, and other streams as they are", async () => {
    h.setup();
    await readAll(trace({ name: "a", mapOutput: (chunks) => (chunks as Loose[]).length }, async function* () {
      yield chunk("x");
      yield chunk("y");
    })());
    const response = trace({ name: "b", mapOutput: (r) => (r as Response).status }, () => new Response("x"))();
    expect(await response.text()).toBe("x");
    await flush();
    expect(h.sent("trace").map((t) => t.output)).toEqual([2, 200]);
  });

  it("records a stream of Node however it is read", async () => {
    h.setup();
    const piped = trace("piped", () => Readable.from(["a", "b"]))();
    await new Promise<void>((resolve) => void piped.on("data", () => undefined).on("end", resolve));
    await readAll(trace("read", () => Readable.from(["c", "d"]))());
    await flush();
    expect(h.sent("trace").map((t) => t.output)).toEqual(["ab", "cd"]);
  });

  it("never writes the insides of a stream found inside the output", async () => {
    h.setup();
    trace("answer", () => ({ id: "conv-1", body: webStream([]), response: new Response("x"), events: (async function* () {})() }))();
    expect((await lastTrace()).output).toEqual({ id: "conv-1", body: "[stream]", response: { status: 200 }, events: "[stream]" });
  });

  it("keeps a page of a list, which can be iterated too, as data", async () => {
    h.setup();
    class Page {
      data = [{ id: "m1" }];
      async *[Symbol.asyncIterator]() {
        yield* this.data;
      }
    }
    trace("models", () => new Page())();
    expect((await lastTrace()).output).toEqual({ data: [{ id: "m1" }] });
  });
});

describe("streams nobody reads to the end", () => {
  it("are sent when the SDK stops, with what was read", async () => {
    h.setup();
    trace("unread", () => webStream(["one"]))();
    const half = trace("half", () => webStream(["one ", "two"]))();
    await half.getReader().read();
    await shutdown();
    const byName = Object.fromEntries(h.sent("trace").map((t) => [t.name, t]));
    expect(byName.unread).toMatchObject({ status: "ok" });
    expect(byName.unread.output).toBeUndefined();
    expect(byName.half).toMatchObject({ status: "ok", output: "one " });
  });

  it("are sent, and forgotten, when the application lets go of them", async () => {
    const { setFlagsFromString } = await import("node:v8");
    const { runInNewContext } = await import("node:vm");
    setFlagsFromString("--expose-gc");
    const gc = runInNewContext("gc") as () => void;
    h.setup();
    for (let i = 0; i < 50; i++) {
      trace("dropped", () => webStream(["one"]))();
      trace("dropped", () => new Response("one"))();
      trace("dropped", async function* () {
        yield 1;
      })();
    }
    for (let i = 0; i < 50 && h.sent("trace").length < 100; i++) {
      gc();
      await new Promise((r) => setTimeout(r, 10));
      await flush();
    }
    // The collector may leave the last ones for later.
    expect(h.sent("trace").length).toBeGreaterThan(100);
  });
});
