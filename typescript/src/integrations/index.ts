import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";
import { safeLog } from "../logger.js";
import { instrumentAnthropic } from "./anthropic.js";
import { instrumentOpenAI } from "./openai.js";
import { instrumentOpenAIAgents } from "./openai-agents.js";
import { registerVercelAITelemetry } from "./vercel-ai.js";

/** Library modules to patch directly, for bundled apps or when auto-detection cannot see them. */
export interface InstrumentModules {
  /** The `openai` module. */
  openai?: unknown;
  /** The `@anthropic-ai/sdk` module. */
  anthropic?: unknown;
  /** The `@openai/agents` or `@openai/agents-core` module. */
  openaiAgents?: unknown;
}

/** Which installed libraries `init()` instruments. All default to true. */
export interface AutoInstrumentOptions {
  openai?: boolean;
  anthropic?: boolean;
  openaiAgents?: boolean;
  /** Registers the AI SDK 7 telemetry integration globally. */
  vercelAI?: boolean;
}

/** Patches the given modules now. */
export function instrument(modules: InstrumentModules): void {
  if (modules.openai) instrumentOpenAI(modules.openai);
  if (modules.anthropic) instrumentAnthropic(modules.anthropic);
  if (modules.openaiAgents) instrumentOpenAIAgents(modules.openaiAgents);
}

interface PackageInfo {
  dir: string;
  manifest: Record<string, unknown>;
}

function appRequire(): NodeRequire | undefined {
  try {
    return createRequire(join(process.cwd(), "package.json"));
  } catch {
    return undefined;
  }
}

/** Finds an installed package from the application's folder, without loading it. */
export function findPackage(name: string, req: NodeRequire | undefined = appRequire()): PackageInfo | undefined {
  const paths = req?.resolve.paths(name) ?? [];
  for (const base of paths) {
    const file = join(base, name, "package.json");
    if (!existsSync(file)) continue;
    try {
      return { dir: dirname(file), manifest: JSON.parse(readFileSync(file, "utf8")) as Record<string, unknown> };
    } catch {
      return undefined;
    }
  }
  return undefined;
}

function pickTarget(value: unknown, conditions: string[]): string | undefined {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    for (const v of value) {
      const found = pickTarget(v, conditions);
      if (found) return found;
    }
    return undefined;
  }
  if (value && typeof value === "object") {
    for (const [key, v] of Object.entries(value as Record<string, unknown>)) {
      if (conditions.includes(key)) {
        const found = pickTarget(v, conditions);
        if (found) return found;
      }
    }
  }
  return undefined;
}

/** The file an ESM `import` of the package loads, read from its `exports` (or `module`/`main`). */
export function esmEntry(pkg: PackageInfo): string | undefined {
  const exp = pkg.manifest.exports as unknown;
  let target: string | undefined;
  if (exp !== undefined) {
    const root = exp && typeof exp === "object" && !Array.isArray(exp) && "." in (exp as object) ? (exp as Record<string, unknown>)["."] : exp;
    target = pickTarget(root, ["node", "import", "module", "default"]);
  }
  target = target ?? (pkg.manifest.module as string | undefined) ?? (pkg.manifest.main as string | undefined) ?? "index.js";
  return join(pkg.dir, target);
}

/** A real dynamic `import()`, kept as is in the CommonJS build, so ES module copies load as ES modules. */
const dynamicImport = (specifier: string): Promise<unknown> => import(specifier);

function loadCjs(name: string, req: NodeRequire | undefined): unknown {
  if (!req) return undefined;
  try {
    req.resolve(name);
  } catch {
    return undefined;
  }
  try {
    return req(name);
  } catch (err) {
    safeLog("debug", `could not require ${name}`, err);
    return undefined;
  }
}

async function loadEsm(name: string, pkg: PackageInfo | undefined): Promise<unknown> {
  if (pkg) {
    const entry = esmEntry(pkg);
    if (entry && existsSync(entry)) {
      try {
        return await dynamicImport(pathToFileURL(entry).href);
      } catch (err) {
        safeLog("debug", `could not import ${entry}`, err);
      }
    }
  }
  try {
    return await dynamicImport(name);
  } catch {
    return undefined;
  }
}

const LIBRARIES: Array<{ key: keyof AutoInstrumentOptions; names: string[]; apply: (mod: unknown) => boolean }> = [
  { key: "openai", names: ["openai"], apply: instrumentOpenAI },
  { key: "anthropic", names: ["@anthropic-ai/sdk"], apply: instrumentAnthropic },
  { key: "openaiAgents", names: ["@openai/agents", "@openai/agents-core"], apply: instrumentOpenAIAgents },
];

/**
 * Instruments what the application has installed. CommonJS copies are patched
 * now; ES module copies, which only load asynchronously, are patched in the
 * returned promise (`ready()` waits for it). Both copies are patched because
 * an application can load either.
 */
export function autoInstrument(options: AutoInstrumentOptions = {}): Promise<void> {
  const req = appRequire();
  const pending: Array<Promise<void>> = [];
  for (const lib of LIBRARIES) {
    if (options[lib.key] === false) continue;
    for (const name of lib.names) {
      const pkg = findPackage(name, req);
      if (!pkg) continue;
      const cjs = loadCjs(name, req);
      if (cjs) lib.apply(cjs);
      pending.push(
        loadEsm(name, pkg).then(
          (esm) => {
            if (esm) lib.apply(esm);
          },
          () => undefined,
        ),
      );
      break;
    }
  }
  if (options.vercelAI !== false) {
    const ai = findPackage("ai", req);
    const major = Number(String(ai?.manifest.version ?? "0").split(".")[0]);
    if (ai && major >= 7) registerVercelAITelemetry();
  }
  return Promise.all(pending).then(() => undefined);
}
