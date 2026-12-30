import { readFileSync, unlinkSync } from "node:fs";
import { notTheApi } from "../client.js";
import { configFilePath, writeConfigFile } from "../config.js";
import { CaudalsAPIError, CaudalsError } from "../errors.js";
import { nodeTransport, sendWithRetry } from "../http.js";
import { userAgent } from "../version.js";
import type { CliIO } from "./run.js";

/** A sign-in that waits for somebody to approve it, kept beside the config file so a second `caudals login` continues it. */
interface Pending {
  base_url: string;
  device_code: string;
  user_code: string;
  verification_url: string;
  /** Milliseconds since 1970. */
  expires_at: number;
  interval: number;
}

interface Answer {
  status: "pending" | "approved" | "denied" | "expired";
  api_key?: string;
  organization?: { id: string; name: string; slug: string };
}

type Env = Record<string, string | undefined>;

/** The coding agent that runs this command, so the approval page can name it. */
export function runningAgent(env: Env): string {
  if (env.CLAUDECODE) return "claude-code";
  if (env.CODEX_SANDBOX || env.CODEX_CI || env.CODEX_THREAD_ID) return "codex";
  if (env.GEMINI_CLI) return "gemini-cli";
  if (env.ANTIGRAVITY_AGENT) return "antigravity";
  if (env.OPENCODE || env.OPENCODE_CLIENT) return "opencode";
  if (env.COPILOT_CLI || env.COPILOT_AGENT_SESSION_ID) return "github-copilot";
  if (env.CURSOR_AGENT) return "cursor";
  const named = (env.AI_AGENT ?? "").toLowerCase();
  return ["claude-code", "codex", "gemini-cli", "antigravity", "opencode", "grok-build", "github-copilot", "cursor"].find((a) => named.startsWith(a)) ?? "cli";
}

async function post<T>(io: CliIO, baseUrl: string, path: string, body: unknown): Promise<T> {
  let response;
  try {
    response = await sendWithRetry(
      io.transport ?? nodeTransport,
      { method: "POST", url: baseUrl + path, headers: { Accept: "application/json", "Content-Type": "application/json", "User-Agent": userAgent() }, body: JSON.stringify(body), timeoutMs: 30_000 },
      { sleep: io.sleep },
    );
  } catch (err) {
    throw new CaudalsError(`Could not reach ${baseUrl}: ${err instanceof Error ? err.message : String(err)}`);
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(response.body.toString("utf8"));
  } catch {
    parsed = undefined;
  }
  if (response.status >= 200 && response.status < 300 && parsed) return parsed as T;
  if (response.status >= 200 && response.status < 300) throw new CaudalsError(notTheApi(baseUrl));
  const error = (parsed as { error?: { code?: string; message?: string } } | undefined)?.error;
  throw new CaudalsAPIError(error?.message ?? `HTTP ${response.status}`, response.status, error?.code ?? "internal", [], response.headers["x-request-id"]);
}

const pendingPath = (env: Env) => `${configFilePath(env)}.login`;

function readPending(env: Env, baseUrl: string): Pending | undefined {
  try {
    const saved = JSON.parse(readFileSync(pendingPath(env), "utf8")) as Pending;
    return saved.base_url === baseUrl && typeof saved.device_code === "string" && saved.expires_at > Date.now() + 5_000 ? saved : undefined;
  } catch {
    return undefined;
  }
}

function forget(env: Env): void {
  try {
    unlinkSync(pendingPath(env));
  } catch {
    // Nothing was waiting.
  }
}

/** Opens Caudals in the browser and waits until somebody approves this computer. */
export async function approveInBrowser(io: CliIO, baseUrl: string): Promise<{ apiKey: string; organization: string }> {
  const collect = (p: Pending) => post<Answer>(io, baseUrl, "/v1/login/token", { device_code: p.device_code });
  let pending = readPending(io.env, baseUrl);
  let answer = pending && (await collect(pending));
  if (!pending || !answer || answer.status === "expired") {
    const client = runningAgent(io.env);
    const started = await post<{ device_code: string; user_code: string; verification_url: string; expires_in: number; interval: number }>(io, baseUrl, "/v1/login", { client });
    const page = new URL(started.verification_url);
    if (page.protocol !== "https:" && page.protocol !== "http:") throw new CaudalsError("The API answered with an address that is not a web page.");
    pending = {
      base_url: baseUrl,
      device_code: started.device_code,
      user_code: started.user_code,
      verification_url: page.href,
      expires_at: Date.now() + started.expires_in * 1000,
      interval: Math.max(1, started.interval),
    };
    writeConfigFile({ ...pending }, pendingPath(io.env));
    io.openUrl?.(page.href);
    answer = { status: "pending" };
  }
  if (answer.status === "pending") {
    io.stderr(`To connect this computer to Caudals, approve it on this page:\n\n  ${pending.verification_url}\n\nCheck that the page shows the code ${pending.user_code}.\n`);
    io.stderr("Waiting for the approval. If this stops before, run `caudals login` again to continue.\n");
  }
  while (answer.status === "pending" && Date.now() < pending.expires_at) {
    await io.sleep(pending.interval * 1000);
    try {
      answer = await collect(pending);
    } catch (err) {
      // A cut in the network, or a busy server, does not end the wait.
      if (err instanceof CaudalsAPIError && err.status < 500 && err.status !== 429) throw err;
    }
  }
  forget(io.env);
  if (answer.status === "approved" && answer.api_key) return { apiKey: answer.api_key, organization: answer.organization?.name ?? "Caudals" };
  throw new CaudalsError(answer.status === "denied" ? "The request was not approved, so nothing was saved." : "Nobody approved the request in time. Run `caudals login` again.");
}
