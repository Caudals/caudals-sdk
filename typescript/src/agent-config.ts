import { agentConfigFingerprint } from "./fingerprint.js";
import { safeLog, warnOnce } from "./logger.js";
import { toJsonValue } from "./serialize.js";
import { canSend, enqueue, getConfig, markConfigSent, setFingerprint } from "./state.js";

export const CHANNELS = ["chat", "voice", "api", "internal"] as const;

export interface PromptConfig {
  name: string;
  content: unknown;
  [key: string]: unknown;
}

export interface ModelConfig {
  provider?: string;
  name: string;
  parameters?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface ToolConfig {
  name: string;
  description?: string;
  parameters?: unknown;
  [key: string]: unknown;
}

/** Anything of the agent that has a name: a string is its name. */
export type Named<T> = Array<string | ({ name: string; [key: string]: unknown } & T)>;

export interface AgentConfigOptions {
  /** The agent's slug or id. Defaults to the agent given to `init()` or `CAUDALS_AGENT`. */
  agent?: string;
  name?: string;
  description?: string;
  /** `chat`, `voice`, `api` or `internal`. */
  channel?: string;
  /** `langgraph`, `openai-agents`, `vercel-ai`, `mastra`, ... */
  framework?: string;
  /** A string (the system prompt), a `{ name: content }` object, or a list. */
  prompts?: string | Record<string, unknown> | Array<string | PromptConfig>;
  /** Model names (`"gpt-5-mini"`) or `{ provider, name, parameters }` objects. */
  models?: string | ModelConfig | Array<string | ModelConfig>;
  /** Tool definitions, OpenAI `{ type: "function", function }` tools, framework tool objects, or an AI SDK tool set. */
  tools?: unknown;
  /** Slugs of the agents this one hands work to. */
  subAgents?: string[];
  /** Where people reach it: `{ name: "Web chat", where: "halvia.com" }`. */
  channels?: Named<{ where?: string }>;
  /** What starts it without a person. */
  automations?: Named<{ trigger?: "schedule" | "event"; when?: string; description?: string }>;
  /** Written procedures it follows for one kind of task. */
  skills?: Named<{ description?: string; content?: string }>;
  /** The MCP servers it uses, with the names of their tools. */
  mcpServers?: Named<{ url?: string; tools?: string[] }>;
  /** Names of the documents and sources it reads. */
  knowledge?: string[];
  /** What it keeps between conversations. */
  memory?: Named<{ description?: string; keptFor?: string }>;
  /** What checks its questions, actions or answers. */
  guardrails?: Named<{ stage?: "question" | "action" | "answer"; description?: string }>;
  /** The hosts it can reach. */
  network?: Named<{ description?: string }>;
  metadata?: Record<string, unknown>;
}

/**
 * Reports what the agent is made of: its prompts, models and tools, and
 * anything else it has. What it leaves out stays as Caudals knows it. A new
 * fingerprint creates a new agent version in Caudals, and later traces of the
 * agent carry it. Returns the fingerprint. Never throws.
 */
export function agentConfig(options: AgentConfigOptions = {}): string | undefined {
  try {
    const agent = options.agent || getConfig().agent;
    if (!agent) {
      warnOnce("agent-config-no-agent", "agentConfig needs an agent (argument, init or CAUDALS_AGENT); nothing recorded");
      return undefined;
    }
    if (options.channel && !(CHANNELS as readonly string[]).includes(options.channel)) {
      safeLog("warn", `channel "${options.channel}" is not one of ${CHANNELS.join(", ")}`);
    }
    const raw: Record<string, unknown> = {
      agent,
      name: options.name,
      description: options.description,
      channel: options.channel,
      framework: options.framework,
      prompts: normalizePrompts(options.prompts),
      models: normalizeModels(options.models),
      tools: normalizeTools(options.tools),
      sub_agents: options.subAgents && options.subAgents.length > 0 ? options.subAgents.map(String) : undefined,
      channels: named(options.channels),
      automations: named(options.automations),
      skills: named(options.skills),
      mcp_servers: named(options.mcpServers),
      knowledge: options.knowledge?.map(String),
      memory: named(options.memory)?.map(({ keptFor, ...m }) => (keptFor === undefined ? m : { ...m, kept_for: keptFor })),
      guardrails: named(options.guardrails),
      network: named(options.network),
      metadata: options.metadata,
    };
    const fields: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(raw)) {
      if (value === undefined || value === null) continue;
      const json = toJsonValue(value);
      if (json !== undefined && json !== null) fields[key] = json;
    }
    const fingerprint = agentConfigFingerprint(fields);
    setFingerprint(agent, fingerprint);
    if (canSend() && markConfigSent(fingerprint)) {
      enqueue({ type: "agent_config", ...fields, fingerprint });
    }
    return fingerprint;
  } catch (err) {
    safeLog("warn", "could not record the agent configuration", err);
    return undefined;
  }
}

function named(items: Named<object> | undefined): Array<{ name: string; [key: string]: unknown }> | undefined {
  return items?.map((item) => (typeof item === "string" ? { name: item } : item));
}

export function normalizePrompts(prompts: AgentConfigOptions["prompts"]): PromptConfig[] | undefined {
  if (prompts === undefined || prompts === null) return undefined;
  if (typeof prompts === "string") return [{ name: "system", content: prompts }];
  if (!Array.isArray(prompts)) {
    return Object.entries(prompts).map(([name, content]) => ({ name, content }));
  }
  return prompts.map((item, index) =>
    typeof item === "string" ? { name: index === 0 ? "system" : `prompt_${index + 1}`, content: item } : item,
  );
}

const PROVIDER_PREFIXES: Array<[string[], string]> = [
  [["gpt-", "o1", "o3", "o4", "chatgpt", "text-embedding", "davinci", "babbage"], "openai"],
  [["claude"], "anthropic"],
  [["gemini", "gemma"], "google"],
  [["mistral", "magistral", "codestral", "ministral", "pixtral"], "mistral"],
  [["command", "embed-", "rerank-"], "cohere"],
  [["deepseek"], "deepseek"],
  [["grok"], "xai"],
  [["llama", "meta-llama"], "meta"],
];

/** Guesses the provider from a model name. Matches the Python SDK. */
export function guessProvider(model: string): string | undefined {
  const text = model.toLowerCase();
  if (text.includes("/")) return text.split("/", 1)[0];
  for (const [prefixes, provider] of PROVIDER_PREFIXES) {
    if (prefixes.some((p) => text.startsWith(p))) return provider;
  }
  return undefined;
}

export function normalizeModels(models: AgentConfigOptions["models"]): ModelConfig[] | undefined {
  if (models === undefined || models === null) return undefined;
  const list = Array.isArray(models) ? models : [models];
  return list.map((item) => {
    if (typeof item !== "string") return item;
    const entry: ModelConfig = { name: item };
    const provider = guessProvider(item);
    if (provider) entry.provider = provider;
    return entry;
  });
}

export function normalizeTools(tools: unknown): ToolConfig[] | undefined {
  if (tools === undefined || tools === null) return undefined;
  if (Array.isArray(tools)) return tools.map((t) => toolDefinition(t));
  if (isToolSet(tools)) {
    // An AI SDK tool set: `{ getWeather: tool({...}), ... }`.
    return Object.entries(tools as Record<string, unknown>).map(([name, t]) => ({ ...toolDefinition(t), name }));
  }
  return [toolDefinition(tools)];
}

function isToolSet(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const v = value as Record<string, unknown>;
  if (typeof v.name === "string" || v.type === "function") return false;
  const entries = Object.values(v);
  return entries.length > 0 && entries.every((e) => !!e && typeof e === "object" && !Array.isArray(e));
}

/** `{ name, description, parameters }` from a definition, an OpenAI tool, a framework tool object or a function. */
export function toolDefinition(tool: unknown): ToolConfig {
  if (typeof tool === "function") return { name: tool.name || "tool" };
  if (!tool || typeof tool !== "object") return { name: String(tool) };
  let t = tool as Record<string, unknown>;
  if (t.type === "function" && t.function && typeof t.function === "object") t = t.function as Record<string, unknown>;
  const out: ToolConfig = { name: typeof t.name === "string" ? t.name : "tool" };
  if (typeof t.description === "string" && t.description) out.description = t.description;
  for (const key of ["parameters", "input_schema", "inputSchema", "params_json_schema", "schema", "args_schema"]) {
    const schema = jsonSchemaOf(t[key]);
    if (schema !== undefined) {
      out.parameters = schema;
      break;
    }
  }
  return out;
}

function jsonSchemaOf(schema: unknown): unknown {
  if (!schema || typeof schema !== "object") return undefined;
  const s = schema as Record<string, unknown>;
  // AI SDK `jsonSchema()` wrappers keep the schema here.
  if (s.jsonSchema && typeof s.jsonSchema === "object") return s.jsonSchema;
  if (typeof s.toJSONSchema === "function") {
    try {
      return (s.toJSONSchema as () => unknown)();
    } catch {
      return undefined;
    }
  }
  // A Zod or other validator object is not JSON Schema: skip it rather than send its internals.
  if ("_def" in s || "_zod" in s || "~standard" in s) return undefined;
  if ("type" in s || "properties" in s || "$schema" in s || "anyOf" in s || "oneOf" in s) return schema;
  return undefined;
}
