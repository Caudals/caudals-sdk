import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { beforeEach, describe, expect, expectTypeOf, it } from "vitest";
import { runCli, type CliIO } from "../src/cli/run.js";
import { serveForever } from "../src/cli/serve.js";
import type { CaudalsClient } from "../src/client.js";
import { CaudalsAPIError, CaudalsError, playground, span } from "../src/index.js";
import { servedPrograms, type ServedCall } from "../src/playground.js";
import { flush } from "../src/state.js";
import { setupHarness, tempDir, TEST_KEY } from "./helpers.js";

const h = setupHarness();
const asked = (content: string, more: Partial<ServedCall> = {}): ServedCall => ({ messages: [{ role: "user", content }], conversation: "conv-1", ...more });
const run = (name: string, call: ServedCall) => servedPrograms().get(name)!.run(call, "patient-agent");

beforeEach(() => servedPrograms().clear());

describe("playground()", () => {
  it("offers a function with what people can change of it", () => {
    const flow = playground(
      "booking_flow",
      { parameters: { retries: true, tone: ["short", "warm"], tries: 2, note: "" }, description: "Books a visit.", timeoutS: 300 },
      (question, parameters) => {
        expectTypeOf(parameters).toEqualTypeOf<{ retries: boolean; tone: "short" | "warm"; tries: number; note: string }>();
        return question;
      },
    );
    playground("chat", (question) => question);
    expect(flow("still a function", { retries: true, tone: "short", tries: 1, note: "" }, { messages: [], conversation: "" })).toBe("still a function");
    expect([...servedPrograms().values()].map((p) => p.offer)).toEqual([
      {
        name: "booking_flow",
        description: "Books a visit.",
        timeout_s: 300,
        parameters: [
          { name: "retries", type: "yes_no", default: true },
          { name: "tone", type: "choice", default: "short", choices: ["short", "warm"] },
          { name: "tries", type: "number", default: 2 },
          { name: "note", type: "text", default: "" },
        ],
      },
      { name: "chat", parameters: [] },
    ]);
  });

  it("says what is wrong with a name, a parameter or a time", () => {
    expect(() => playground("two words", () => "")).toThrow(CaudalsError);
    expect(() => playground("x", { parameters: { tone: [] } }, () => "")).toThrow("The parameter tone is a boolean, a number, a text or a list of texts");
    expect(() => playground("x", { timeoutS: 1000 }, () => "")).toThrow("timeoutS goes from 5 to 600");
    expect(() => playground("x", {} as never)).toThrow("needs a function");
  });

  it("answers with the usual parameters and the ones somebody changed", async () => {
    h.setup();
    const got: unknown[] = [];
    playground("flow", { parameters: { retries: true, tries: 2 } }, (question, parameters, call) => {
      got.push(question, parameters, call.conversation, call.messages.length);
      return { text: "Moved to Friday.", context: ["Open on Fridays"], tool_calls: [{ name: "move", arguments: { day: "Friday" } }, "not one"] };
    });
    const messages = [
      { role: "user", content: "Hello" },
      { role: "assistant", content: "Hi" },
      { role: "user", content: "Move my visit" },
    ] as ServedCall["messages"];
    const { ms, ...answer } = await run("flow", asked("", { messages, parameters: { tries: 3 } }));
    expect(got).toEqual(["Move my visit", { retries: true, tries: 3 }, "conv-1", 3]);
    expect(ms).toBeGreaterThanOrEqual(0);
    expect(answer).toEqual({ text: "Moved to Friday.", context: ["Open on Fridays"], tool_calls: [{ name: "move", arguments: { day: "Friday" } }] });
  });

  it("says where an error was", async () => {
    h.setup();
    class SlotConflict extends Error {}
    function reserve(): never {
      throw new SlotConflict("that slot is taken");
    }
    playground("flow", () => reserve());
    expect((await run("flow", asked("Hello"))).error).toBe("SlotConflict in reserve(): that slot is taken");
  });

  it("makes each answer a trace of development", async () => {
    h.setup();
    playground("flow", { parameters: { retries: true } }, () => span({ kind: "tool", name: "timetable" }, () => "Friday"));
    await run("flow", asked("When?", { parameters: { retries: false } }));
    await flush();
    const [trace] = h.api.stored("trace").values();
    expect(trace).toMatchObject({ agent: "patient-agent", environment: "development", session_id: "conv-1", tags: ["playground"], metadata: { caudals_program: "flow", parameters: { retries: false } }, output: "Friday" });
    expect([...h.api.stored("span").values()].map((s) => s.trace_id)).toEqual([trace.id]);
  });
});

describe("caudals serve", () => {
  const until = async (done: () => boolean) => {
    for (let i = 0; i < 500 && !done(); i++) await new Promise((r) => setTimeout(r, 10));
  };

  async function serve(args: string[], stop = new AbortController()) {
    const err: string[] = [];
    const io: CliIO = {
      stdout: () => undefined,
      stderr: (t) => void err.push(t),
      env: { CAUDALS_CONFIG: join(tempDir(), "config.json"), CAUDALS_API_KEY: TEST_KEY, CAUDALS_BASE_URL: h.api.url },
      readSecret: async () => "",
      sleep: async () => undefined,
      untilStopped: () => stop.signal,
    };
    const code = await runCli(["serve", ...args], io);
    return { code, stderr: err.join("") };
  }

  function file(name: string, text: string): string {
    const dir = tempDir();
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, name), text);
    return join(dir, name);
  }

  it("answers what people ask until it is stopped", async () => {
    h.setup();
    // The file has its own copy of the package, as a project does.
    const agent = file(
      "agent.mjs",
      `const programs = globalThis[Symbol.for("caudals.playground")];
       programs.set("booking_flow", { name: "booking_flow", offer: { name: "booking_flow", parameters: [] }, agent: () => "patient-agent", run: async (call) => ({ text: "Moved: " + call.messages[0].content, ms: 5 }) });`,
    );
    h.api.questions.push({ ...asked("Move my visit"), id: "one", program: "program-booking_flow" }, { ...asked("Again"), id: "two", program: "program-booking_flow" });
    const stop = new AbortController();
    void until(() => h.api.said.size === 2).then(() => stop.abort());
    const { code, stderr } = await serve([agent, "--name", "Ana-MacBook"], stop);
    expect(code).toBe(0);
    expect(h.api.requestsTo("/v1/programs")[0].body).toEqual({ agent: "patient-agent", computer: "Ana-MacBook", programs: [{ name: "booking_flow", parameters: [] }] });
    expect(h.api.said.get("one")).toEqual({ text: "Moved: Move my visit", ms: 5 });
    expect(h.api.requestsTo("/v1/programs/stop")[0].body).toEqual({ programs: ["program-booking_flow"] });
    expect(stderr).toContain("booking_flow is ready in the playground of Patient agent");
    expect(stderr).toContain("Stopped");
    expect(stderr).not.toContain(TEST_KEY);
  });

  it("never has more questions than it said", async () => {
    h.setup();
    let busy = 0;
    let most = 0;
    playground("slow", async () => {
      most = Math.max(most, ++busy);
      await new Promise((r) => setTimeout(r, 15));
      busy--;
      return "ok";
    });
    for (let n = 0; n < 5; n++) h.api.questions.push({ ...asked("Hello"), id: String(n), program: "program-slow" });
    const stop = new AbortController();
    void until(() => h.api.said.size === 5).then(() => stop.abort());
    await serve([file("slow.mjs", ""), "--agent", "patient-agent", "--at-once", "2"], stop);
    expect(h.api.said.size).toBe(5);
    expect(most).toBe(2);
  });

  it("waits when Caudals does not answer, and stops when the key is refused", async () => {
    const failures = [new Error("no network"), new CaudalsAPIError("down", 503, "unavailable"), new CaudalsAPIError("wait", 429, "rate_limited"), new CaudalsAPIError("no", 401, "unauthenticated")];
    const client = { request: async () => { throw failures.shift(); } } as unknown as CaudalsClient; // prettier-ignore
    const pauses: number[] = [];
    const going = serveForever({ client, programs: new Map(), agent: "patient-agent", atOnce: 1, log: () => undefined, sleep: async (ms) => void pauses.push(ms), signal: new AbortController().signal });
    await expect(going).rejects.toMatchObject({ status: 401 });
    expect(pauses).toEqual([1000, 2000, 4000]);
  });

  it("says what is missing", async () => {
    h.setup();
    for (const [args, said] of [
      [[file("empty.mjs", ""), "--agent", "patient-agent"], "has no function given to playground()"],
      [[file("broken.mjs", "throw new Error('oh no')")], "did not load: Error: oh no"],
      [[resolve("none.mjs")], "no such file"],
      [[file("empty.mjs", ""), "--at-once", "50"], "1 to 32"],
      [[], "missing <file>"],
    ] as Array<[string[], string]>) {
      const { code, stderr } = await serve(args);
      expect(code).toBe(2);
      expect(stderr).toContain(said);
    }
    expect(h.api.requestsTo("/v1/programs")).toEqual([]);
  });
});
