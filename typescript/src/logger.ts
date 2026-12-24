/**
 * The SDK's logger. Tracing never throws into the host application: problems
 * are reported here instead. By default warnings and errors are printed to
 * stderr as `[caudals] ...` lines; debug lines need `debug: true` or
 * `CAUDALS_DEBUG=1`.
 */
export interface Logger {
  debug(message: string, ...details: unknown[]): void;
  info(message: string, ...details: unknown[]): void;
  warn(message: string, ...details: unknown[]): void;
  error(message: string, ...details: unknown[]): void;
}

function write(level: string, message: string, details: unknown[]): void {
  try {
    const extra = details
      .map((d) => (d instanceof Error ? `${d.name}: ${d.message}` : typeof d === "string" ? d : safeString(d)))
      .filter((s) => s.length > 0)
      .join(" ");
    process.stderr.write(`[caudals] ${level}${message}${extra ? ` ${extra}` : ""}\n`);
  } catch {
    // Logging must never throw.
  }
}

function safeString(value: unknown): string {
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

export function createConsoleLogger(options: { debug?: boolean } = {}): Logger {
  return {
    debug: (m, ...d) => {
      if (options.debug) write("debug: ", m, d);
    },
    info: (m, ...d) => {
      if (options.debug) write("", m, d);
    },
    warn: (m, ...d) => write("warning: ", m, d),
    error: (m, ...d) => write("error: ", m, d),
  };
}

let current: Logger = createConsoleLogger({ debug: isTruthy(process.env.CAUDALS_DEBUG) });
const warnedOnce = new Set<string>();

export function getLogger(): Logger {
  return current;
}

export function setLogger(logger: Logger): void {
  current = logger;
}

/** Logs a warning only the first time `key` is seen in this process. */
export function warnOnce(key: string, message: string, ...details: unknown[]): void {
  if (warnedOnce.has(key)) return;
  warnedOnce.add(key);
  safeLog("warn", message, ...details);
}

export function resetWarnings(): void {
  warnedOnce.clear();
}

/** Calls the logger and swallows anything a custom logger throws. */
export function safeLog(level: keyof Logger, message: string, ...details: unknown[]): void {
  try {
    current[level](message, ...details);
  } catch {
    // A custom logger that throws must not break the host application.
  }
}

export function isTruthy(value: string | undefined): boolean {
  if (value === undefined) return false;
  return ["1", "true", "yes", "on"].includes(value.trim().toLowerCase());
}
