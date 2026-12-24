import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";
import { DEFAULT_BASE_URL } from "./version.js";

/** What `caudals login` saves. Shared with the Python CLI. */
export interface StoredConfig {
  api_key?: string;
  base_url?: string;
  [key: string]: unknown;
}

type Env = Record<string, string | undefined>;

/** `$CAUDALS_CONFIG`, else `$XDG_CONFIG_HOME/caudals/config.json`, else `~/.config/caudals/config.json`. */
export function configFilePath(env: Env = process.env): string {
  if (env.CAUDALS_CONFIG) return env.CAUDALS_CONFIG;
  const base = env.XDG_CONFIG_HOME || join(homedir(), ".config");
  return join(base, "caudals", "config.json");
}

/** Reads the config file; a missing or unreadable file is an empty config. */
export function readConfigFile(path: string = configFilePath()): StoredConfig {
  try {
    if (!existsSync(path)) return {};
    const parsed = JSON.parse(readFileSync(path, "utf8")) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as StoredConfig) : {};
  } catch {
    return {};
  }
}

/** Writes the config file with mode 0600 inside a 0700 folder. */
export function writeConfigFile(config: StoredConfig, path: string = configFilePath()): void {
  const dir = dirname(path);
  const existed = existsSync(dir);
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  // Tighten the folder we own (the default `caudals` folder, or one just made), never a folder
  // that $CAUDALS_CONFIG happens to point into.
  if (!existed || basename(dir) === "caudals") {
    try {
      chmodSync(dir, 0o700);
    } catch {
      // Not ours to change; the file mode still protects the key.
    }
  }
  const tmp = `${path}.${process.pid}.tmp`;
  writeFileSync(tmp, `${JSON.stringify(config, null, 2)}\n`, { mode: 0o600 });
  chmodSync(tmp, 0o600);
  renameSync(tmp, path);
  chmodSync(path, 0o600);
}

export function deleteConfigKey(key: keyof StoredConfig, path: string = configFilePath()): boolean {
  const config = readConfigFile(path);
  if (!(key in config)) return false;
  delete config[key];
  if (Object.keys(config).length === 0) {
    try {
      unlinkSync(path);
    } catch {
      // Already gone.
    }
  } else {
    writeConfigFile(config, path);
  }
  return true;
}

/** `false`, `0`, `no` and `off` turn a flag off; `true`, `1`, `yes` and `on` turn it on. */
export function parseFlag(value: string | undefined): boolean | undefined {
  if (value === undefined) return undefined;
  const v = value.trim().toLowerCase();
  if (["false", "0", "no", "off"].includes(v)) return false;
  if (["true", "1", "yes", "on"].includes(v)) return true;
  return undefined;
}

export function normalizeBaseUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

export interface Credentials {
  apiKey?: string;
  baseUrl: string;
}

/** Argument, then environment, then the config file, then the default. */
export function resolveCredentials(
  options: { apiKey?: string; baseUrl?: string } = {},
  env: Env = process.env,
): Credentials {
  const needsFile = !options.apiKey && !env.CAUDALS_API_KEY;
  const needsFileUrl = !options.baseUrl && !env.CAUDALS_BASE_URL;
  const file = needsFile || needsFileUrl ? readConfigFile(configFilePath(env)) : {};
  const apiKey = options.apiKey || env.CAUDALS_API_KEY || (typeof file.api_key === "string" ? file.api_key : undefined);
  const baseUrl = normalizeBaseUrl(
    options.baseUrl || env.CAUDALS_BASE_URL || (typeof file.base_url === "string" ? file.base_url : "") || DEFAULT_BASE_URL,
  );
  return { apiKey: apiKey || undefined, baseUrl };
}
