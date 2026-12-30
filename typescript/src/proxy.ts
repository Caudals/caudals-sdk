/**
 * The proxy variables of the environment, `HTTPS_PROXY`, `HTTP_PROXY` and
 * `NO_PROXY`, for `node:http`, which does not read them in every version of
 * Node. Without them, nothing of this runs.
 */
import * as http from "node:http";
import * as https from "node:https";
import type { Socket } from "node:net";
import * as tls from "node:tls";

type Env = Record<string, string | undefined>;

export class ProxyError extends Error {}

/** Whether `NO_PROXY` asks to reach this host directly: `*`, a host, a domain with everything under it, each with a port or without. */
function isExcluded(url: URL, list: string): boolean {
  const host = url.hostname.replace(/^\[|\]$/g, "").toLowerCase();
  const port = url.port || (url.protocol === "https:" ? "443" : "80");
  return list
    .toLowerCase()
    .split(/[\s,]+/)
    .some((entry) => {
      if (entry === "*") return true;
      const [, bracketed, name, wanted] = /^(?:\[([^\]]+)\]|([^:]*|.*:.*:.*))(?::(\d+))?$/.exec(entry) ?? [];
      const domain = (bracketed ?? name ?? "").replace(/^\*?\./, "");
      return domain !== "" && (!wanted || wanted === port) && (host === domain || host.endsWith(`.${domain}`));
    });
}

/** The proxy for an address, or undefined to go straight to it. The names in lower case win, as in curl and in Python. */
export function proxyFor(url: URL, env: Env = process.env): URL | undefined {
  const secure = url.protocol === "https:";
  // In a CGI script, HTTP_PROXY is a header that whoever calls it can send.
  const value = secure ? env.https_proxy || env.HTTPS_PROXY : env.http_proxy || (env.REQUEST_METHOD ? undefined : env.HTTP_PROXY);
  if (!value?.trim()) return undefined;
  if (isExcluded(url, env.no_proxy || env.NO_PROXY || "")) return undefined;
  const text = value.trim();
  let proxy: URL;
  try {
    proxy = new URL(/^[a-z][a-z\d+.-]*:\/\//i.test(text) ? text : `http://${text}`);
  } catch {
    // Not the value itself: it may hold a password.
    throw new ProxyError(`${secure ? "HTTPS_PROXY" : "HTTP_PROXY"} is not an address, such as http://proxy.example:3128`);
  }
  if (proxy.protocol !== "http:" && proxy.protocol !== "https:") throw new ProxyError(`${secure ? "HTTPS_PROXY" : "HTTP_PROXY"} has a ${proxy.protocol.slice(0, -1)} proxy; only http and https are supported`);
  return proxy;
}

function authorization(proxy: URL): Record<string, string> {
  if (!proxy.username && !proxy.password) return {};
  const plain = (text: string) => {
    try {
      return decodeURIComponent(text);
    } catch {
      return text;
    }
  };
  return { "Proxy-Authorization": `Basic ${Buffer.from(`${plain(proxy.username)}:${plain(proxy.password)}`).toString("base64")}` };
}

const KEEP = { keepAlive: true, keepAliveMsecs: 30_000, maxSockets: 16 };
const hostOf = (url: URL) => url.hostname.replace(/^\[|\]$/g, "");

/** Asks the proxy for a tunnel, and speaks TLS with the API through it. */
class TunnelAgent extends https.Agent {
  constructor(private readonly proxy: URL) {
    super(KEEP);
  }

  override createConnection(options: https.RequestOptions, done?: (err: Error | null, socket?: any) => void): undefined {
    const { proxy } = this;
    const host = String(options.host ?? "");
    const target = `${host.includes(":") ? `[${host}]` : host}:${options.port ?? 443}`;
    const connect = (proxy.protocol === "https:" ? https : http).request({
      method: "CONNECT",
      host: hostOf(proxy),
      port: proxy.port || (proxy.protocol === "https:" ? 443 : 80),
      path: target,
      headers: { Host: target, ...authorization(proxy) },
      agent: false,
      timeout: options.timeout ?? 10_000,
    });
    let over = false;
    const finish = (err: Error | null, socket?: Socket) => {
      if (over) return;
      over = true;
      done?.(err, socket);
    };
    connect.once("connect", (response: http.IncomingMessage, socket: Socket) => {
      if (response.statusCode !== 200) {
        socket.destroy();
        finish(new ProxyError(`the proxy ${proxy.host} refused the connection (${response.statusCode} ${response.statusMessage ?? ""})`.replace(" )", ")")));
        return;
      }
      socket.setTimeout(0);
      // The request waits for its own TLS handshake, as in a connection without a proxy.
      finish(null, tls.connect({ ...(options as tls.ConnectionOptions), host: undefined, port: undefined, path: undefined, socket }));
    });
    connect.once("timeout", () => connect.destroy(new ProxyError(`the proxy ${proxy.host} did not answer`)));
    connect.once("error", (err) => finish(err instanceof ProxyError ? err : new ProxyError(`could not reach the proxy ${proxy.host}: ${err.message || (err as NodeJS.ErrnoException).code}`)));
    connect.once("response", (response) => {
      response.resume();
      finish(new ProxyError(`the proxy ${proxy.host} refused the connection (${response.statusCode})`));
    });
    connect.end();
    return undefined;
  }
}

const tunnels = new Map<string, TunnelAgent>();
const forwards = new Map<string, http.Agent>();

/** The options of a request that change for it to go through the proxy, or undefined when there is none. */
export function throughProxy(url: URL, env?: Env): { lib: typeof http | typeof https; options: https.RequestOptions } | undefined {
  const proxy = proxyFor(url, env);
  if (!proxy) return undefined;
  if (url.protocol === "https:") {
    let agent = tunnels.get(proxy.href);
    if (!agent) tunnels.set(proxy.href, (agent = new TunnelAgent(proxy)));
    return { lib: https, options: { agent } };
  }
  // Without TLS there is no tunnel: the proxy gets the whole address, and asks for us.
  const lib = proxy.protocol === "https:" ? https : http;
  let agent = forwards.get(proxy.protocol);
  if (!agent) forwards.set(proxy.protocol, (agent = new lib.Agent(KEEP)));
  return {
    lib,
    options: {
      protocol: proxy.protocol,
      hostname: hostOf(proxy),
      port: proxy.port || (proxy.protocol === "https:" ? 443 : 80),
      path: url.href.replace(/#.*$/, ""),
      headers: { Host: url.host, ...authorization(proxy) },
      agent,
    },
  };
}
