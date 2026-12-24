import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, afterEach, beforeAll, beforeEach } from "vitest";
import { init, type InitOptions } from "../src/index.js";
import { resetWarnings, setLogger, type Logger } from "../src/logger.js";
import { resetState, shutdown } from "../src/state.js";
import { startMockApi, TEST_KEY, type MockApi } from "./mock-api.js";

export { TEST_KEY };

// Tests never read the developer's own key or config file.
for (const key of Object.keys(process.env)) if (key.startsWith("CAUDALS_")) delete process.env[key];
process.env.CAUDALS_CONFIG = join(mkdtempSync(join(tmpdir(), "caudals-config-")), "config.json");

export interface LogLine {
  level: string;
  message: string;
}

/** A logger that keeps lines instead of printing them. */
export function captureLogger(lines: LogLine[]): Logger {
  const push = (level: string) => (message: string, ...details: unknown[]) =>
    lines.push({ level, message: [message, ...details.map((d) => (d instanceof Error ? d.message : String(d)))].join(" ") });
  return { debug: push("debug"), info: push("info"), warn: push("warn"), error: push("error") };
}

export const noSleep = (): Promise<void> => Promise.resolve();

export interface Harness {
  api: MockApi;
  logs: LogLine[];
  sleeps: number[];
  /** Configures the SDK against the mock, with no timer flush and instant retries. */
  setup(options?: InitOptions): void;
  /** Ingested events of a type, in the order they arrived. */
  sent(type?: string): Array<Record<string, unknown>>;
}

/** Starts one mock API for the file and resets the SDK around each test. */
export function setupHarness(): Harness {
  const harness = { logs: [] as LogLine[], sleeps: [] as number[] } as Harness;
  beforeAll(async () => {
    harness.api = await startMockApi();
  });
  afterAll(async () => {
    await harness.api.close();
  });
  beforeEach(() => {
    harness.api.reset();
    harness.logs.length = 0;
    harness.sleeps.length = 0;
    resetWarnings();
  });
  afterEach(async () => {
    await shutdown();
    resetState();
    setLogger(captureLogger([]));
  });
  harness.setup = (options: InitOptions = {}) => {
    resetState();
    init({
      apiKey: TEST_KEY,
      baseUrl: harness.api.url,
      agent: "patient-agent",
      autoInstrument: false,
      flushIntervalMs: 60_000,
      logger: captureLogger(harness.logs),
      retry: {
        sleep: (ms: number) => {
          harness.sleeps.push(ms);
          return Promise.resolve();
        },
      },
      ...options,
    });
  };
  harness.sent = (type?: string) => harness.api.events.filter((e) => !type || e.type === type);
  return harness;
}

export function tempDir(prefix = "caudals-test-"): string {
  return mkdtempSync(join(tmpdir(), prefix));
}
