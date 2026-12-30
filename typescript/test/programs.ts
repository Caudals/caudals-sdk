import { spawn, type ChildProcess } from "node:child_process";
import { writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { buildSync } from "esbuild";
import { tempDir } from "./helpers.js";

const src = resolve(import.meta.dirname, "../src");
const built = new Map<string, string>();

/** The SDK or the command line in one file, as a program of its own runs it. */
function bundle(entry: string): string {
  let file = built.get(entry);
  if (!file) {
    file = join(tempDir(), entry === "index" ? "caudals.mjs" : "cli.cjs");
    buildSync({ entryPoints: [join(src, entry === "index" ? "index.ts" : "cli/main.ts")], outfile: file, bundle: true, platform: "node", target: "node18", format: entry === "index" ? "esm" : "cjs", logLevel: "error" });
    built.set(entry, file);
  }
  return file;
}

export interface Ended {
  code: number | null;
  stdout: string;
  stderr: string;
  ms: number;
}

type Env = Record<string, string | undefined>;

function start(args: string[], env: Env, onOutput?: (child: ChildProcess, text: string) => void): Promise<Ended> {
  const clean = Object.fromEntries(Object.entries(process.env).filter(([name]) => !/_proxy$/i.test(name) && name !== "NODE_OPTIONS" && !name.startsWith("VITEST")));
  const started = Date.now();
  const child = spawn(process.execPath, args, { env: { ...clean, ...env }, stdio: ["ignore", "pipe", "pipe"] });
  const out = { stdout: "", stderr: "" };
  for (const name of ["stdout", "stderr"] as const) {
    child[name].setEncoding("utf8").on("data", (text: string) => {
      out[name] += text;
      onOutput?.(child, text);
    });
  }
  return new Promise((done, reject) => {
    child.on("error", reject);
    child.on("close", (code) => done({ code, ...out, ms: Date.now() - started }));
  });
}

/** Runs a program that imports the SDK as `caudals`. */
export function runProgram(code: string, env: Env = {}): Promise<Ended> {
  const file = join(tempDir(), "program.mjs");
  writeFileSync(file, `import * as caudals from ${JSON.stringify(pathToFileURL(bundle("index")).href)};\n${code}\n`);
  return start([file], env);
}

/** Runs the `caudals` command. */
export function runCommand(args: string[], env: Env = {}, onOutput?: (child: ChildProcess, text: string) => void): Promise<Ended> {
  return start([bundle("cli"), ...args], env, onOutput);
}
