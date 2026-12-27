/**
 * `caudals serve my_agent.ts`: the functions given to `playground()` wait here for questions. This asks Caudals for work, so
 * nothing on this computer is open to the internet.
 */
import { existsSync } from "node:fs";
import { hostname } from "node:os";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import type { CaudalsClient } from "../client.js";
import { CaudalsAPIError, CaudalsError } from "../errors.js";
import { servedPrograms, type ServedCall, type ServedProgram } from "../playground.js";
import { positiveInteger, str, UsageError } from "./args.js";
import { short } from "./format.js";
import type { Command, Context } from "./resources.js";

const WAIT_S = 20;
const BUSY_MS = 15_000;
const USAGE = "caudals serve <file> [--agent A] [--name COMPUTER] [--at-once N]";

type Made = { agent: { slug: string; name: string }; url: string; programs: Array<{ id: string; name: string }> };
type Next = { calls: Array<ServedCall & { id: string; program: string }> };

/** Everything outside the file: what it asks Caudals, and how long it waits between tries. */
export interface ServeOptions {
  client: CaudalsClient;
  programs: Map<string, ServedProgram>;
  agent: string;
  atOnce: number;
  log(text: string): void;
  sleep(ms: number): Promise<void>;
  signal: AbortSignal;
}

/** Asks for questions and answers them until the signal says to stop. */
export async function serveForever({ client, programs, agent, atOnce, log, sleep, signal }: ServeOptions): Promise<void> {
  const ids = [...programs.keys()];
  const busy = new Set<Promise<void>>();
  const answer = async (call: Next["calls"][number]) => {
    const program = programs.get(call.program);
    if (!program) return;
    const given = await program.run(call, agent);
    log(`${program.name}  ${(given.ms / 1000).toFixed(1)}s  ${given.error ?? short({ messages: call.messages }, 60)}`);
    await client.request("POST", `/v1/programs/calls/${encodeURIComponent(call.id)}`, { body: given }).catch((err: unknown) => {
      if (!(err instanceof CaudalsAPIError && err.status === 404)) log(`The answer was not sent: ${err instanceof Error ? err.message : String(err)}`); // 404: nobody waits for it any more
    });
  };
  const stopped = new Promise<void>((done) => signal.addEventListener("abort", () => done(), { once: true }));
  let pause = 1000;
  while (!signal.aborted) {
    if (busy.size >= atOnce) {
      let timer: NodeJS.Timeout | undefined;
      await Promise.race([...busy, stopped, new Promise((done) => (timer = setTimeout(done, BUSY_MS)))]);
      clearTimeout(timer);
    }
    const most = atOnce - busy.size;
    try {
      const next = await Promise.race([client.request<Next>("POST", "/v1/programs/next", { body: { programs: ids, most, wait: most ? WAIT_S : 0 } }), stopped]);
      pause = 1000;
      for (const call of next?.calls ?? []) {
        const going: Promise<void> = answer(call).finally(() => busy.delete(going));
        busy.add(going);
      }
    } catch (err) {
      if (err instanceof CaudalsAPIError && err.status !== 429 && err.status < 500) throw err;
      log(`Caudals did not answer (${err instanceof Error ? err.message : String(err)}). Trying again in ${pause / 1000} s`);
      await Promise.race([sleep(pause), stopped]);
      pause = Math.min(pause * 2, 30_000);
    }
  }
}

export async function load(file: string): Promise<void> {
  if (!existsSync(file)) throw new UsageError(`no such file: ${file}`);
  try {
    await import(pathToFileURL(resolve(file)).href);
  } catch (err) {
    if ((err as { code?: string }).code === "ERR_UNKNOWN_FILE_EXTENSION") {
      throw new UsageError("this Node.js does not read TypeScript. Use Node.js 22.18 or later, or give it the compiled file");
    }
    if (err instanceof CaudalsError) throw new UsageError(err.message);
    throw new UsageError(`${file} did not load: ${err instanceof Error ? (err.stack ?? err.message) : String(err)}`);
  }
}

export const serve: Command = {
  usage: USAGE,
  takes: 1,
  flags: { agent: { value: true }, name: { value: true }, "at-once": { value: true } },
  async run(ctx: Context) {
    const [file] = ctx.parsed.positionals;
    if (!file) throw new UsageError(`missing <file>. Usage: ${USAGE}`);
    const atOnce = positiveInteger(str(ctx.parsed, "at-once"), "at-once") ?? 4;
    if (atOnce > 32) throw new UsageError("--at-once goes from 1 to 32");
    const client = ctx.client();
    // What the file traces goes to the same place.
    if (str(ctx.parsed, "api-key")) process.env.CAUDALS_API_KEY = str(ctx.parsed, "api-key");
    if (str(ctx.parsed, "base-url")) process.env.CAUDALS_BASE_URL = str(ctx.parsed, "base-url");
    await load(file);
    const found = [...servedPrograms().values()];
    if (found.length === 0) throw new UsageError(`${file} has no function given to playground()`);
    const agent = str(ctx.parsed, "agent") ?? found.map((p) => p.agent()).find(Boolean) ?? process.env.CAUDALS_AGENT;
    if (!agent) throw new UsageError("say the agent: --agent, or caudals.init({ agent }) in the file");
    const computer = (str(ctx.parsed, "name") ?? hostname().split(".")[0]).slice(0, 80) || "This computer";
    const made = await client.request<Made>("POST", "/v1/programs", { body: { agent, computer, programs: found.map((p) => p.offer) } });
    const programs = new Map(made.programs.map((p) => [p.id, servedPrograms().get(p.name) as ServedProgram]));
    ctx.err(`${found.map((p) => p.name).join(", ")} ${found.length === 1 ? "is" : "are"} ready in the playground of ${made.agent.name}: ${made.url}`);
    ctx.err("Leave this running. Ctrl-C to stop.");
    const stop = ctx.untilStopped();
    try {
      await serveForever({ client, programs, agent: made.agent.slug, atOnce, log: (text) => ctx.err(text), sleep: ctx.sleep, signal: stop });
    } finally {
      await client.request("POST", "/v1/programs/stop", { body: { programs: [...programs.keys()] } }).catch(() => undefined); // it notices by itself within a minute
    }
    ctx.err("Stopped");
    return 0;
  },
};
