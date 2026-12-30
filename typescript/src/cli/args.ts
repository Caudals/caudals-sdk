/** A small argument parser: `--flag value`, `--flag=value`, short aliases, repeated flags and positionals. */

export class UsageError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UsageError";
  }
}

export interface FlagSpec {
  /** Takes a value (`--agent A`); otherwise a boolean switch. */
  value?: boolean;
  /** May be given more than once; the values are collected in order. */
  multiple?: boolean;
  alias?: string;
}

export interface Parsed {
  positionals: string[];
  flags: Record<string, string | string[] | boolean | undefined>;
}

export function parseArgs(argv: string[], spec: Record<string, FlagSpec>): Parsed {
  const aliases = new Map<string, string>();
  for (const [name, s] of Object.entries(spec)) if (s.alias) aliases.set(s.alias, name);
  const flags: Parsed["flags"] = {};
  const positionals: string[] = [];
  let onlyPositionals = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (onlyPositionals || arg === "-" || !arg.startsWith("-")) {
      positionals.push(arg);
      continue;
    }
    if (arg === "--") {
      onlyPositionals = true;
      continue;
    }
    let name: string;
    let inline: string | undefined;
    if (arg.startsWith("--")) {
      const eq = arg.indexOf("=");
      name = eq === -1 ? arg.slice(2) : arg.slice(2, eq);
      inline = eq === -1 ? undefined : arg.slice(eq + 1);
    } else {
      const short = arg.slice(1);
      const long = aliases.get(short);
      if (!long) throw new UsageError(`unknown option ${arg}`);
      name = long;
    }
    const s = spec[name];
    if (!s) throw new UsageError(`unknown option --${name}`);
    if (!s.value) {
      if (inline !== undefined) throw new UsageError(`--${name} takes no value`);
      flags[name] = true;
      continue;
    }
    let value = inline;
    if (value === undefined) {
      if (i + 1 >= argv.length) throw new UsageError(`--${name} needs a value`);
      value = argv[++i];
      // `--agent --json` forgot the agent. A value that does start like an option goes after an equals sign.
      if (value.startsWith("--") && Object.hasOwn(spec, value.slice(2).split("=")[0])) throw new UsageError(`--${name} needs a value`);
    }
    if (s.multiple) {
      const list = (flags[name] as string[] | undefined) ?? [];
      list.push(value);
      flags[name] = list;
    } else {
      flags[name] = value;
    }
  }
  return { positionals, flags };
}

export function str(parsed: Parsed, name: string): string | undefined {
  const v = parsed.flags[name];
  return typeof v === "string" ? v : undefined;
}

export function bool(parsed: Parsed, name: string): boolean {
  return parsed.flags[name] === true;
}

export function list(parsed: Parsed, name: string): string[] {
  const v = parsed.flags[name];
  return Array.isArray(v) ? v : typeof v === "string" ? [v] : [];
}

export function positiveNumber(value: string | undefined, name: string): number | undefined {
  if (value === undefined) return undefined;
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) throw new UsageError(`--${name} must be a positive number`);
  return n;
}

export function positiveInteger(value: string | undefined, name: string): number | undefined {
  const n = positiveNumber(value, name);
  if (n !== undefined && !Number.isInteger(n)) throw new UsageError(`--${name} must be a whole number`);
  return n;
}
