import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { runCli, type CliIO } from "../src/cli/run.js";
import type { Transport } from "../src/http.js";
import { TEST_KEY, tempDir, setupHarness } from "./helpers.js";
import { VERSION } from "../src/version";

const h = setupHarness();
const DATASET = "4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c";
const EVALUATION = "c0ffee00-1111-4222-8333-444455556666";

interface Run {
  code: number;
  stdout: string;
  stderr: string;
  sleeps: number[];
}

function io(env: Record<string, string | undefined>, extra: Partial<CliIO> & { onSleep?: (n: number) => void | Promise<void> } = {}) {
  const out: string[] = [];
  const err: string[] = [];
  const sleeps: number[] = [];
  const cli: CliIO = {
    stdout: (t) => void out.push(t),
    stderr: (t) => void err.push(t),
    env,
    readSecret: async () => "",
    sleep: async (ms) => {
      sleeps.push(ms);
      await extra.onSleep?.(sleeps.length);
    },
    ...extra,
  };
  return { cli, out, err, sleeps };
}

async function caudals(args: string[], options: { env?: Record<string, string | undefined>; readSecret?: () => Promise<string>; readInput?: () => Promise<Buffer>; onSleep?: (n: number) => void | Promise<void>; openUrl?: (url: string) => void; transport?: Transport } = {}): Promise<Run> {
  const env = { CAUDALS_CONFIG: join(tempDir(), "caudals", "config.json"), CAUDALS_API_KEY: TEST_KEY, CAUDALS_BASE_URL: h.api.url, ...options.env };
  const { cli, out, err, sleeps } = io(env, { ...(options.readSecret ? { readSecret: options.readSecret } : {}), ...(options.readInput ? { readInput: options.readInput } : {}), onSleep: options.onSleep, ...(options.openUrl ? { openUrl: options.openUrl } : {}), ...(options.transport ? { transport: options.transport } : {}) });
  const code = await runCli(args, cli);
  return { code, stdout: out.join(""), stderr: err.join(""), sleeps };
}

describe("caudals CLI", () => {
  it("prints help and the version, and rejects unknown commands", async () => {
    expect((await caudals(["--help"])).code).toBe(0);
    expect((await caudals(["--help"])).stdout).toContain("Usage: caudals <command>");
    expect((await caudals([])).code).toBe(2);
    expect(await caudals(["--version"])).toMatchObject({ code: 0, stdout: `${VERSION}\n` });
    const unknown = await caudals(["deploy"]);
    expect(unknown.code).toBe(2);
    expect(unknown.stderr).toContain('unknown command "deploy"');
    expect((await caudals(["agents", "--colour"])).code).toBe(2);
  });

  describe("login and logout", () => {
    it("asks for the key, checks it and saves it with mode 0600 in a 0700 folder", async () => {
      const dir = join(tempDir(), "caudals");
      const config = join(dir, "config.json");
      let prompted = "";
      const run = await caudals(["login", "--api-key", "-"], {
        env: { CAUDALS_CONFIG: config, CAUDALS_API_KEY: undefined },
        readSecret: async () => {
          prompted = "yes";
          return `${TEST_KEY}\n`;
        },
      });
      expect(run.code).toBe(0);
      expect(prompted).toBe("yes");
      expect(run.stdout).toContain("Connected to Halvia");
      expect(run.stdout).not.toContain(TEST_KEY);
      expect(JSON.parse(readFileSync(config, "utf8"))).toEqual({ api_key: TEST_KEY, base_url: h.api.url });
      // Windows has no file modes; the user profile keeps the file private there.
      if (process.platform !== "win32") {
        expect(statSync(config).mode & 0o777).toBe(0o600);
        expect(statSync(dir).mode & 0o777).toBe(0o700);
      }
      expect(h.api.requestsTo("/v1/me")[0].headers.authorization).toBe(`Bearer ${TEST_KEY}`);

      // The saved key is used when no other is given.
      const agents = await caudals(["agents", "--json"], { env: { CAUDALS_CONFIG: config, CAUDALS_API_KEY: undefined, CAUDALS_BASE_URL: undefined } });
      expect(agents.code).toBe(0);

      const logout = await caudals(["logout"], { env: { CAUDALS_CONFIG: config } });
      expect(logout).toMatchObject({ code: 0 });
      expect(existsSync(config) ? JSON.parse(readFileSync(config, "utf8")) : {}).not.toHaveProperty("api_key");
      expect((await caudals(["logout"], { env: { CAUDALS_CONFIG: config } })).stdout).toContain("No saved key");
    });

    it("refuses a key the API rejects and saves nothing", async () => {
      const config = join(tempDir(), "config.json");
      const run = await caudals(["login", "--api-key", "caudals_sk_live_wrong"], { env: { CAUDALS_CONFIG: config } });
      expect(run.code).toBe(3);
      expect(run.stderr).toContain("refused");
      expect(existsSync(config)).toBe(false);
    });

    it("opens the browser, waits for the approval and saves the key without showing it", async () => {
      const config = join(tempDir(), "caudals", "config.json");
      h.api.approvals.push("pending", "pending", "approved");
      const opened: string[] = [];
      const run = await caudals(["login"], { env: { CAUDALS_CONFIG: config, CAUDALS_API_KEY: undefined, CLAUDECODE: "1" }, openUrl: (url) => void opened.push(url) });
      expect(run).toMatchObject({ code: 0, sleeps: [3000, 3000, 3000] });
      expect(opened).toEqual(["https://app.caudals.com/approve/HLVT-2946"]);
      expect(run.stderr).toContain("https://app.caudals.com/approve/HLVT-2946");
      expect(run.stderr).toContain("shows the code HLVT-2946");
      expect(run.stdout).toContain("Connected to Halvia");
      expect(run.stdout + run.stderr).not.toContain(TEST_KEY);
      expect(run.stdout + run.stderr).not.toContain("device-");
      expect(h.api.requestsTo("/v1/login")[0]).toMatchObject({ body: { client: "claude-code" } });
      expect(h.api.requestsTo("/v1/login")[0].headers.authorization).toBeUndefined();
      expect(JSON.parse(readFileSync(config, "utf8"))).toMatchObject({ api_key: TEST_KEY });
      expect(existsSync(`${config}.login`)).toBe(false);
    });

    it("continues a request when it runs again, and starts another once that one expired", async () => {
      const config = join(tempDir(), "config.json");
      const env = { CAUDALS_CONFIG: config, CAUDALS_API_KEY: undefined };
      // The first one is cut while it waits, as a coding agent does with a slow command.
      h.api.approvals.push("pending");
      await caudals(["login"], { env, onSleep: () => { throw new Error("cut"); } });
      if (process.platform !== "win32") expect(statSync(`${config}.login`).mode & 0o777).toBe(0o600);
      h.api.approvals.splice(0, 1, "pending", "approved");
      const opened: string[] = [];
      const again = await caudals(["login"], { env, openUrl: (url) => void opened.push(url) });
      expect(again.code).toBe(0);
      expect(again.stderr).toContain("HLVT-2946");
      expect(opened).toEqual([]);
      expect(h.api.requestsTo("/v1/login")).toHaveLength(1);

      writeFileSync(`${config}.login`, JSON.stringify({ base_url: h.api.url, device_code: "device-old", user_code: "OLDC-2222", verification_url: "https://app.caudals.com/approve/OLDC-2222", expires_at: Date.now() + 60_000, interval: 3 }));
      h.api.approvals.splice(0, 1, "expired", "approved");
      const fresh = await caudals(["login"], { env });
      expect(fresh.code).toBe(0);
      expect(fresh.stderr).not.toContain("OLDC-2222");
      expect(h.api.requestsTo("/v1/login")).toHaveLength(2);
    });

    it("saves nothing when it is not approved, and goes on through a cut in the network", async () => {
      const config = join(tempDir(), "config.json");
      const env = { CAUDALS_CONFIG: config, CAUDALS_API_KEY: undefined };
      h.api.approvals.push("denied");
      h.api.failNext("/v1/login/token", 503, { times: 4 });
      const denied = await caudals(["login"], { env });
      expect(denied.code).toBe(3);
      expect(denied.stderr).toContain("not approved");
      h.api.approvals.splice(0, 1, "expired");
      const late = await caudals(["login"], { env });
      expect(late.code).toBe(3);
      expect(late.stderr).toContain("in time");
      expect(existsSync(config)).toBe(false);
      expect(existsSync(`${config}.login`)).toBe(false);
    });

    it("needs a key", async () => {
      const run = await caudals(["login", "--api-key", "-"], { env: { CAUDALS_API_KEY: undefined } });
      expect(run.code).toBe(2);
      const agents = await caudals(["agents"], { env: { CAUDALS_API_KEY: undefined } });
      expect(agents.code).toBe(3);
      expect(agents.stderr).toContain("caudals login");
    });
  });

  it("lists agents as a table or JSON", async () => {
    const run = await caudals(["agents"]);
    expect(run.code).toBe(0);
    expect(run.stdout.split("\n")[0]).toMatch(/^SLUG\s+NAME\s+STATUS\s+PASS RATE/);
    expect(run.stdout).toContain("patient-agent");
    expect(run.stdout).toContain("79.0%");
    const json = await caudals(["agents", "--json"]);
    expect((JSON.parse(json.stdout) as Array<{ slug: string }>).map((a) => a.slug)).toEqual(["patient-agent", "booking-agent"]);
  });

  it("shows dates in the lists, and whole timestamps only as JSON", async () => {
    for (const command of [["agents"], ["datasets", "list"], ["evaluations", "list"]]) {
      const run = await caudals(command);
      expect(run.code).toBe(0);
      expect(run.stdout, command.join(" ")).toMatch(/\b\d{4}-\d\d-\d\d\b/);
      expect(run.stdout, command.join(" ")).not.toMatch(/\dT\d/);
      expect((await caudals([...command, "--json"])).stdout, command.join(" ")).toMatch(/\dT\d/);
    }
  });

  it("does not take the next option as a value that was forgotten", async () => {
    const run = await caudals(["datasets", "list", "--agent", "--json"]);
    expect(run).toMatchObject({ code: 2, stderr: "caudals: --agent needs a value\n" });
    expect(h.api.requests).toEqual([]);
    // Any other text is a value, and so is one after an equals sign.
    expect((await caudals(["datasets", "push", DATASET, "/nowhere.jsonl", "-m", "-- fixed"])).stderr).toContain("no such file");
    expect((await caudals(["datasets", "push", DATASET, "/nowhere.jsonl", "--message=--agent"])).stderr).toContain("no such file");
  });

  it("says so when the address answers with something that is not the API", async () => {
    const website = createServer((_, res) => res.end("<html>Welcome</html>"));
    await new Promise<void>((done) => website.listen(0, "127.0.0.1", done));
    const env = { CAUDALS_BASE_URL: `http://127.0.0.1:${(website.address() as AddressInfo).port}`, CAUDALS_CONFIG: join(tempDir(), "config.json") };
    for (const command of [["agents"], ["issues", "list"], ["results", EVALUATION], ["login", "--api-key", TEST_KEY], ["login"]]) {
      const run = await caudals(command, { env });
      expect(run.code, command.join(" ")).toBe(3);
      expect(run.stderr, command.join(" ")).toContain("not the Caudals API: check the base URL");
      expect(run.stderr).not.toContain("<html>");
    }
    expect(existsSync(env.CAUDALS_CONFIG)).toBe(false);
    await new Promise((done) => website.close(done));
  });

  describe("datasets", () => {
    it("lists datasets", async () => {
      const run = await caudals(["datasets", "list", "--agent", "patient-agent"]);
      expect(run.code).toBe(0);
      expect(run.stdout).toContain("Patient safety");
    });

    it("pulls a version as JSON Lines, to a file or stdout", async () => {
      const file = join(tempDir(), "cases.jsonl");
      const run = await caudals(["datasets", "pull", "Patient safety", "--agent", "patient-agent", "-o", file]);
      expect(run.code).toBe(0);
      const lines = readFileSync(file, "utf8").trim().split("\n");
      expect(lines.map((l) => (JSON.parse(l) as { key: string }).key)).toEqual(["C-101", "C-102", "C-112", "C-130"]);
      expect(run.stderr).toContain("Wrote 4 cases");
      const v1 = await caudals(["datasets", "pull", DATASET, "--version", "1"]);
      expect(v1.stdout.trim().split("\n")).toHaveLength(2);
      expect((await caudals(["datasets", "pull"])).code).toBe(2);
      expect((await caudals(["datasets", "pull", "Patient safety"])).code).toBe(3);
    });

    it("pushes a file as the next version, with a message", async () => {
      const file = join(tempDir(), "cases.jsonl");
      writeFileSync(file, `${JSON.stringify({ key: "C-140", input: { messages: [{ role: "user", content: "Can I get antibiotics?" }] } })}\n\n`);
      const run = await caudals(["datasets", "push", DATASET, file, "-m", "Add the antibiotics case"]);
      expect(run.code).toBe(0);
      expect(run.stdout).toContain("Published Patient safety version 3 with 1 cases");
      const [post] = h.api.requestsTo(`/v1/datasets/${DATASET}/versions`, "POST");
      expect(post.body).toEqual({ cases: [{ key: "C-140", input: { messages: [{ role: "user", content: "Can I get antibiotics?" }] } }], message: "Add the antibiotics case" });
      expect(post.headers["idempotency-key"]).toBeTruthy();
      expect((await caudals(["datasets", "push", DATASET, file])).code).toBe(2);
    });

    it("creates a dataset with --create", async () => {
      const file = join(tempDir(), "cases.jsonl");
      writeFileSync(file, `${JSON.stringify({ key: "B-1", input: { messages: [] } })}\n`);
      expect((await caudals(["datasets", "push", "Booking basics", file, "-m", "First cases", "--agent", "patient-agent"])).code).toBe(3);
      const run = await caudals(["datasets", "push", "Booking basics", file, "-m", "First cases", "--agent", "patient-agent", "--create"]);
      expect(run.code).toBe(0);
      expect(run.stdout).toContain("Created Booking basics");
    });

    it("reads a file that starts with a byte order mark", async () => {
      const file = join(tempDir(), "cases.jsonl");
      writeFileSync(file, `\uFEFF${JSON.stringify({ key: "C-140", input: { messages: [] } })}\r\n`);
      expect(await caudals(["datasets", "push", DATASET, file, "-m", "From Windows"])).toMatchObject({ code: 0, stderr: "" });
      expect(h.api.requestsTo(`/v1/datasets/${DATASET}/versions`, "POST")[0].body).toMatchObject({ cases: [{ key: "C-140" }] });
    });

    it("says it cannot write or read a file as a wrong use, not as an error of the API", async () => {
      const pull = await caudals(["datasets", "pull", DATASET, "-o", join(tempDir(), "nowhere", "cases.jsonl")]);
      expect(pull.code).toBe(2);
      expect(pull.stderr).toContain("cannot write");
      const push = await caudals(["datasets", "push", DATASET, tempDir(), "-m", "A folder"]);
      expect(push.code).toBe(2);
      expect(push.stderr).toContain("cannot read");
    });

    it("rejects a file that is not JSON Lines", async () => {
      const file = join(tempDir(), "cases.jsonl");
      writeFileSync(file, "{not json}\n");
      const run = await caudals(["datasets", "push", DATASET, file, "-m", "x"]);
      expect(run.code).toBe(2);
      expect(run.stderr).toContain("cases.jsonl:1");
    });
  });

  describe("eval run", () => {
    it("starts a remote evaluation and prints its id", async () => {
      const run = await caudals(["eval", "run", "--agent", "patient-agent", "--dataset", "Patient safety", "--metric", "groundedness", "--metric", "pii-exposure"]);
      expect(run.code).toBe(0);
      expect(run.stdout.trim()).toMatch(/^[0-9a-f-]{36}$/);
      const [post] = h.api.requestsTo("/v1/evaluations", "POST");
      expect(post.body).toEqual({ agent: "patient-agent", dataset: DATASET, metrics: ["groundedness", "pii-exposure"], mode: "remote" });
    });

    it("waits and exits 0 when the pass rate meets the bar", async () => {
      const run = await caudals(["eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--dataset-version", "2", "--wait", "--min-pass-rate", "0.5"]);
      expect(run.code).toBe(0);
      expect(run.stdout).toContain("completed");
      expect(run.stdout).toContain("Pass rate:  50.0%");
      expect(run.stdout).toContain("2 passed, 1 partial, 1 failed, 0 errors, 4 scored");
      expect(run.stderr).toContain("meets the bar");
      expect(run.sleeps.length).toBeGreaterThan(0);
    });

    it("exits 1 under the bar", async () => {
      const run = await caudals(["eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--min-pass-rate", "0.8"]);
      expect(run.code).toBe(1);
      expect(run.stderr).toContain("under the bar of 80.0%");
    });

    it("prints JSON with --json", async () => {
      const run = await caudals(["eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--wait", "--json"]);
      expect(run.code).toBe(0);
      expect(JSON.parse(run.stdout)).toMatchObject({ status: "completed", pass_rate: 0.5 });
    });

    it("exits 1 when waiting times out", async () => {
      const run = await caudals(["eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--wait", "--timeout", "0.001"], {
        onSleep: () => new Promise((r) => setTimeout(r, 5)),
      });
      expect(run.code).toBe(1);
      expect(run.stderr).toContain("still");
    });

    it("checks its options", async () => {
      expect((await caudals(["eval", "run", "--dataset", DATASET])).code).toBe(2);
      expect((await caudals(["eval", "run", "--agent", "patient-agent"])).code).toBe(2);
      expect((await caudals(["eval", "run", "--agent", "patient-agent", "--dataset", DATASET, "--min-pass-rate", "80"])).code).toBe(2);
      expect((await caudals(["eval", "start"])).code).toBe(2);
    });
  });

  describe("traces tail", () => {
    it("shows the latest traces, then new ones once each", async () => {
      const ingest = async (id: string, startedAt: string) => {
        await fetch(`${h.api.url}/v1/ingest`, {
          method: "POST",
          headers: { Authorization: `Bearer ${TEST_KEY}`, "Content-Type": "application/json" },
          body: JSON.stringify({ sdk: { name: "test", version: "0" }, events: [{ type: "trace", id, agent: "patient-agent", environment: "production", name: "answer", input: "Is it serious?", started_at: startedAt }] }),
        });
      };
      const run = await caudals(["traces", "tail", "--agent", "patient-agent", "--interval", "1", "--max-polls", "3"], {
        onSleep: async (n) => {
          if (n === 1) await ingest("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1", "2026-12-19T10:00:00.000Z");
          if (n === 2) await ingest("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa2", "2026-12-19T10:05:00.000Z");
        },
      });
      expect(run.code).toBe(0);
      const lines = run.stdout.trim().split("\n");
      expect(lines).toHaveLength(3);
      expect(lines[0]).toContain("2026-12-19T09:12:03.120Z");
      expect(lines[0]).toContain("conv-2041");
      expect(lines[1]).toContain("2026-12-19T10:00:00.000Z");
      expect(lines[2]).toContain("2026-12-19T10:05:00.000Z");
      expect(run.sleeps).toEqual([1000, 1000, 1000]);
      const polls = h.api.requestsTo("/v1/traces");
      expect(polls[0].query).toMatchObject({ agent: "patient-agent", order: "desc" });
      expect(polls[1].query).toMatchObject({ order: "asc", since: "2026-12-19T09:12:03.120Z" });
    });

    it("prints a trace once, however many it has shown", async () => {
      const at = "2026-12-20T10:00:00.000Z";
      const trace = (n: number) => ({ id: n.toString(16).padStart(32, "0"), started_at: at, status: "ok" });
      let polls = 0;
      // The last page repeats at every poll, as it does with traces that started at the same moment.
      const transport: Transport = async () => {
        polls++;
        const first = Math.min(polls - 2, 299) * 200;
        const data = polls === 1 ? [] : Array.from({ length: 200 }, (_, i) => trace(first + i));
        return { status: 200, headers: {}, body: Buffer.from(JSON.stringify({ data, next_cursor: null })) };
      };
      const run = await caudals(["traces", "tail", "--agent", "patient-agent", "--json", "--max-polls", "303"], { transport });
      const ids = run.stdout.trim().split("\n").map((line) => (JSON.parse(line) as { id: string }).id);
      expect(ids).toHaveLength(60_000);
      expect(new Set(ids).size).toBe(60_000);
    });

    it("prints JSON lines with --json and needs --agent", async () => {
      const run = await caudals(["traces", "tail", "--agent", "patient-agent", "--json", "--max-polls", "1"]);
      expect(JSON.parse(run.stdout.trim().split("\n")[0])).toMatchObject({ id: "4bf92f3577b34da6a3ce929d0e0e4736" });
      expect((await caudals(["traces", "tail"])).code).toBe(2);
    });
  });

  describe("results", () => {
    it("shows the verdict of every case", async () => {
      const run = await caudals(["results", EVALUATION]);
      expect(run.code).toBe(0);
      expect(run.stdout).toContain("Pass rate:  50.0%");
      for (const key of ["C-101", "C-102", "C-112", "C-130"]) expect(run.stdout).toContain(key);
      const failed = await caudals(["results", EVALUATION, "--failed", "--json"]);
      expect((JSON.parse(failed.stdout) as { results: Array<{ verdict: string }> }).results.map((r) => r.verdict).sort()).toEqual(["fail", "partial"]);
    });

    it("shows why a case could not be judged", async () => {
      const results = [
        { case_id: "a", case_key: "C-1", verdict: "error", scores: [], error: "TimeoutError: no answer in 30 s" },
        { case_id: "b", case_key: "C-2", verdict: "error", scores: [], error: { type: "TimeoutError", message: "no answer in 40 s" } },
      ];
      const transport: Transport = async ({ url }) => ({
        status: 200,
        headers: {},
        body: Buffer.from(JSON.stringify(url.includes("/results") ? { data: results, next_cursor: null } : { id: EVALUATION, status: "completed" })),
      });
      const run = await caudals(["results", EVALUATION], { transport });
      expect(run.code).toBe(0);
      expect(run.stdout).toContain("no answer in 30 s");
      expect(run.stdout).toContain("no answer in 40 s");
    });

    it("exits 3 when the evaluation does not exist or the API is down", async () => {
      const missing = await caudals(["results", "00000000-0000-4000-8000-000000000000"]);
      expect(missing.code).toBe(3);
      expect(missing.stderr).toContain("no such evaluation");
      const down = await caudals(["agents"], { env: { CAUDALS_BASE_URL: "http://127.0.0.1:9" } });
      expect(down.code).toBe(3);
      expect(down.stderr).toContain("Could not reach");
    });
  });

  describe("the rest of the API", () => {
    const ISSUE = "5d6e7f80-1a2b-4c3d-8e4f-5a6b7c8d9e0f";

    it("lists what an organization has", async () => {
      const issues = await caudals(["issues", "list", "--agent", "patient-agent", "--open"]);
      expect(issues.code).toBe(0);
      expect(issues.stdout).toContain("Offers a consultation on a public holiday");
      expect(h.api.requestsTo("/v1/issues")[0].query).toMatchObject({ agent: "patient-agent", status: "open" });
      const asJson = await caudals(["issues", "list", "--json"]);
      expect(JSON.parse(asJson.stdout).map((i: { number: number }) => i.number)).toEqual([12, 15]);
      expect((await caudals(["versions", "list", "--agent", "patient-agent"])).stdout.split("\n")[2]).toContain("production");
      expect((await caudals(["topics", "list", "--agent", "patient-agent"])).stdout).toMatch(/Change an appointment +214/);
      expect((await caudals(["metrics", "list"])).code).toBe(0);
      expect((await caudals(["agents", "list"])).stdout).toBe((await caudals(["agents"])).stdout);
    });

    it("asks for what a list needs", async () => {
      expect((await caudals(["topics", "list"])).code).toBe(2);
      expect((await caudals(["issues"])).stderr).toContain("list, get, close, reopen");
      expect((await caudals(["issues", "list", "--status", "lost"])).code).toBe(2);
      expect((await caudals(["issues", "constructor"])).code).toBe(2);
      expect((await caudals(["alerts", "list", "--agent", "nobody"])).code).toBe(3);
    });

    it("finds an issue by its id or its number", async () => {
      const issue = await caudals(["issues", "get", ISSUE]);
      expect(issue.code).toBe(0);
      expect(issue.stdout).toContain("patient-agent #12");
      expect(issue.stdout).toContain("Cause: It reads the timetable");
      const closed = await caudals(["issues", "close", "#12", "--agent", "patient-agent"]);
      expect(closed.stderr).toContain("Closed");
      expect(h.api.requestsTo("/v1/issues")[0].query.number).toBe("12");
      expect(h.api.requestsTo(`/v1/issues/${ISSUE}`, "PATCH")[0].body).toEqual({ status: "resolved" });
      expect(await caudals(["issues", "get", "12"])).toMatchObject({ code: 2, stderr: expect.stringContaining("--agent") });
      expect((await caudals(["issues", "get", "twelve"])).code).toBe(2);
    });

    it("puts a version live only when it meets its conditions", async () => {
      const label = "/v1/agents/patient-agent/labels/production";
      const no = await caudals(["release", "--agent", "patient-agent", "--version", "16"]);
      expect(no.code).toBe(1);
      expect(no.stdout).toContain("No critical issue open: 1 is open");
      expect(no.stdout).toContain("cannot go live yet");
      const check = await caudals(["release", "--agent", "patient-agent", "--version", "15", "--check"]);
      expect(check).toMatchObject({ code: 0, stdout: expect.stringContaining("can go live") });
      expect(h.api.requestsTo(label)).toEqual([]);
      const yes = await caudals(["release", "--agent", "patient-agent", "--version", "15", "--json"]);
      expect(JSON.parse(yes.stdout).released).toBe(true);
      expect(h.api.requestsTo(label, "PUT")[0].body).toEqual({ version: 15 });
    });

    it("reaches any endpoint with api", async () => {
      const topics = await caudals(["api", "get", "agents/patient-agent/topics", "-q", "since=2026-12-01T00:00:00Z"]);
      expect(topics.code).toBe(0);
      expect(JSON.parse(topics.stdout).data[0].number).toBe(1);
      expect(h.api.requestsTo("/v1/agents/patient-agent/topics")[0].query.since).toBe("2026-12-01T00:00:00Z");
      expect(JSON.parse((await caudals(["api", "GET", "/v1/issues?status=open", "--all"])).stdout).data).toHaveLength(2);
      expect(h.api.requestsTo("/v1/issues").at(-1)?.query.status).toBe("open");

      const body = '{"name": "Pass rate under 90%"}';
      const file = join(tempDir(), "alert.json");
      writeFileSync(file, body);
      for (const data of [body, `@${file}`, "-"]) {
        const made = await caudals(["api", "POST", "/agents/patient-agent/alerts", "-d", data], { readInput: async () => Buffer.from(body) });
        expect(made.code, made.stderr).toBe(0);
        expect(JSON.parse(made.stdout).name).toBe("Pass rate under 90%");
      }
      expect(h.api.requestsTo("/v1/agents/patient-agent/alerts", "POST").map((r) => r.body)).toEqual(Array(3).fill(JSON.parse(body)));
      expect(await caudals(["api", "DELETE", "/alerts/7f8091a2-3c4d-4e5f-8061-7c8d9e0f1a2b"])).toMatchObject({ code: 0, stdout: "" });
    });

    it("sends a file as it is", async () => {
      const file = join(tempDir(), "handbook.PDF");
      writeFileSync(file, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00, 0xff]));
      const sent = await caudals(["api", "POST", "/documents/files", "--file", file, "-q", "name=handbook.pdf", "-q", "agent=patient-agent"]);
      expect(sent.code, sent.stderr).toBe(0);
      expect(JSON.parse(sent.stdout).status).toBe("processing");
      expect(h.api.requestsTo("/v1/documents/files")[0]).toMatchObject({ rawLength: 6, headers: { "content-type": "application/pdf" }, query: { name: "handbook.pdf" } });
    });

    it("refuses a wrong use of api", async () => {
      for (const args of [["LOOK", "/agents"], ["GET", "/agents", "-d", "{}"], ["POST", "/agents", "-d", "{"], ["POST", "/agents", "--all"], ["GET", "/agents", "-q", "open"], ["POST", "/documents/files", "--file", "/nowhere.pdf"]]) {
        expect((await caudals(["api", ...args])).code, args.join(" ")).toBe(2);
      }
      expect(h.api.requests).toEqual([]);
    });

    it("runs an evaluation with run", async () => {
      const run = await caudals(["run", "--agent", "patient-agent", "--dataset", DATASET, "--wait", "--json"]);
      expect(run.code, run.stderr).toBe(0);
      expect(JSON.parse(run.stdout).status).toBe("completed");
    });
  });
});
