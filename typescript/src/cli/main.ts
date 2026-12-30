#!/usr/bin/env node
import { spawn } from "node:child_process";
import { runCli, type CliIO } from "./run.js";

/** Reads a line from the terminal without echoing it; reads stdin whole when it is not a terminal. */
function readSecret(prompt: string): Promise<string> {
  const stdin = process.stdin;
  if (!stdin.isTTY) {
    return new Promise((resolve, reject) => {
      let data = "";
      stdin.setEncoding("utf8");
      stdin.on("data", (chunk: string) => (data += chunk));
      stdin.on("end", () => resolve(data.split(/\r?\n/)[0] ?? ""));
      stdin.on("error", reject);
    });
  }
  return new Promise((resolve) => {
    process.stderr.write(prompt);
    let value = "";
    stdin.setRawMode(true);
    stdin.resume();
    stdin.setEncoding("utf8");
    const done = (result: string | null) => {
      stdin.setRawMode(false);
      stdin.pause();
      stdin.removeListener("data", onData);
      process.stderr.write("\n");
      if (result === null) process.exit(130);
      resolve(result);
    };
    const onData = (chunk: string) => {
      for (const ch of chunk) {
        if (ch === "\r" || ch === "\n" || ch === "\u0004") return done(value);
        if (ch === "\u0003") return done(null);
        if (ch === "\u007f" || ch === "\b") value = value.slice(0, -1);
        else if (ch >= " ") value += ch;
      }
    };
    stdin.on("data", onData);
  });
}

async function readInput(): Promise<Buffer> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk as string));
  return Buffer.concat(chunks);
}

/** Best effort: the address is printed too, so without a screen, or over SSH, the person opens it on another computer. */
function openUrl(url: string): void {
  const { env, platform } = process;
  if (env.SSH_CONNECTION || (platform === "linux" && !env.DISPLAY && !env.WAYLAND_DISPLAY)) return;
  const [command, args] = platform === "darwin" ? ["open", [url]] : platform === "win32" ? ["rundll32", ["url.dll,FileProtocolHandler", url]] : ["xdg-open", [url]];
  spawn(command, args as string[], { stdio: "ignore", detached: true }).on("error", () => undefined).unref();
}

const io: CliIO = {
  stdout: (text) => {
    process.stdout.write(text);
  },
  stderr: (text) => {
    process.stderr.write(text);
  },
  env: process.env,
  readSecret,
  readInput,
  openUrl,
  untilStopped: () => {
    const stop = new AbortController();
    process.removeAllListeners("SIGINT");
    for (const signal of ["SIGINT", "SIGTERM"] as const) {
      process.once(signal, () => {
        stop.abort();
        process.once("SIGINT", () => process.exit(130)); // the second time, at once
        setTimeout(() => process.exit(0), 1500).unref();
      });
    }
    return stop.signal;
  },
  sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
};

// `traces tail` runs until it is stopped, so that is its good end. Anything else was cut.
const follows = process.argv[2] === "traces";
process.on("SIGINT", () => process.exit(follows ? 0 : 130));

// `caudals … | head` closes the pipe before the end. The command still ends with its own exit code.
for (const stream of [process.stdout, process.stderr]) {
  stream.on("error", (err: NodeJS.ErrnoException) => {
    if (err.code !== "EPIPE") throw err;
    if (follows) process.exit(0);
  });
}

runCli(process.argv.slice(2), io).then(
  (code) => {
    process.exitCode = code;
  },
  (err: unknown) => {
    process.stderr.write(`caudals: ${err instanceof Error ? err.message : String(err)}\n`);
    process.exitCode = 3;
  },
);
