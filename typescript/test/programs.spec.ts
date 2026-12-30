import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { TEST_KEY, setupHarness, tempDir } from "./helpers.js";
import { runCommand, runProgram } from "./programs.js";

const h = setupHarness();
const env = (url = h.api.url) => ({ CAUDALS_API_KEY: TEST_KEY, CAUDALS_BASE_URL: url, CAUDALS_CONFIG: join(tempDir(), "none.json"), CAUDALS_AGENT: "patient-agent" });
const TRACES = (n: number) => `const f = caudals.trace((x) => x, { name: "f" }); for (let i = 0; i < ${n}; i++) f(i);`;

describe("a program that ends", () => {
  it("sends what it traced, with no flush", async () => {
    const run = await runProgram(TRACES(250), env());
    expect(run).toMatchObject({ code: 0, stderr: "" });
    expect(h.sent("trace")).toHaveLength(250);
  });

  it("sends the text of a stream that nobody read to the end", async () => {
    const run = await runProgram(
      `const f = caudals.trace(async function* () { yield "one "; yield "two "; yield "three"; }, { name: "f" });
       const it = f()[Symbol.asyncIterator](); await it.next(); await it.next();`,
      env(),
    );
    expect(run).toMatchObject({ code: 0, stderr: "" });
    expect(h.sent("trace").map((t) => t.output)).toEqual(["one two "]);
  });

  it.concurrent("does not wait for minutes when the API is not there, and says what was lost", async () => {
    const run = await runProgram(`${TRACES(9_000)} process.exitCode = 4;`, env("http://127.0.0.1:9"));
    expect(run.code).toBe(4);
    expect(run.stderr).toMatch(/ended with \d+ events not sent/);
    expect(run.stderr).not.toContain(TEST_KEY);
    expect(run.ms).toBeLessThan(12_000);
  }, 20_000);

  it.concurrent("does not wait for an API that takes the call and never answers", async () => {
    const silent = createServer(() => undefined);
    await new Promise<void>((done) => silent.listen(0, "127.0.0.1", done));
    const run = await runProgram(TRACES(3), env(`http://127.0.0.1:${(silent.address() as AddressInfo).port}`));
    expect(run.code).toBe(0);
    expect(run.stderr).toContain("could not send 3 events");
    expect(run.ms).toBeLessThan(8_000);
    silent.closeAllConnections();
    silent.close();
  }, 20_000);
});

describe("the caudals command as a program", () => {
  const RUN = ["eval", "run", "--agent", "patient-agent", "--dataset", "Patient safety", "--wait"];

  it.skipIf(process.platform === "win32")("ends with 130 when it is cut while it waits, and with 0 when it only follows", async () => {
    let cut = false;
    const stop = (word: string) => (child: { kill(signal: "SIGINT"): boolean }, text: string) => {
      if (!cut && text.includes(word)) cut = child.kill("SIGINT");
    };
    expect(await runCommand(RUN, env(), stop("Started"))).toMatchObject({ code: 130 });
    cut = false;
    expect(await runCommand(["traces", "tail", "--agent", "patient-agent"], env(), stop("Following"))).toMatchObject({ code: 0 });
  });

  it("ends well when nobody reads its output any more", async () => {
    const run = await runCommand(["datasets", "pull", "Patient safety", "--agent", "patient-agent"], env(), (child) => child.stdout?.destroy());
    expect(run.stderr).not.toContain("EPIPE");
    expect(run.code).toBe(0);
    let lines = 0;
    const tail = await runCommand(["traces", "tail", "--agent", "patient-agent", "--interval", "0.01"], env(), (child) => {
      child.stdout?.destroy();
      // Something new to write, once nobody reads.
      const started_at = new Date(Date.now() + lines++).toISOString();
      void fetch(`${h.api.url}/v1/ingest`, { method: "POST", headers: { Authorization: `Bearer ${TEST_KEY}`, "Content-Type": "application/json" }, body: JSON.stringify({ sdk: { name: "test", version: "0" }, events: [{ type: "trace", id: "b".repeat(31) + lines, agent: "patient-agent", started_at }] }) });
    });
    expect(tail.stderr).not.toContain("EPIPE");
    expect(tail.code).toBe(0);
  });
});
