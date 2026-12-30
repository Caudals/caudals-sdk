import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { createServer, request as httpRequest, type Server } from "node:http";
import { createServer as createSecureServer } from "node:https";
import { connect, type AddressInfo, type Socket } from "node:net";
import { join } from "node:path";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { nodeTransport } from "../src/http.js";
import { proxyFor } from "../src/proxy.js";
import { TEST_KEY, setupHarness, tempDir } from "./helpers.js";
import { runCommand, runProgram } from "./programs.js";

const h = setupHarness();
const NAMES = ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy", "REQUEST_METHOD"];
const portOf = (server: Server) => (server.address() as AddressInfo).port;
const listen = (server: Server) => new Promise<void>((done) => server.listen(0, "127.0.0.1", done));

/** A proxy that notes what it is asked, with a password when it is given one. */
class Proxy {
  asked: string[] = [];
  credentials: Array<string | undefined> = [];
  password?: string;
  silent = false;
  private sockets = new Set<Socket>();
  readonly server = createServer((req, res) => {
    this.asked.push(`${req.method} ${req.url}`);
    this.credentials.push(req.headers["proxy-authorization"]);
    const url = new URL(req.url ?? "");
    const { "proxy-authorization": _, ...headers } = req.headers;
    req.pipe(httpRequest(url, { method: req.method, headers }, (answer) => {
      res.writeHead(answer.statusCode ?? 0, answer.headers);
      answer.pipe(res);
    }));
  });

  constructor() {
    this.server.on("connection", (socket) => {
      this.sockets.add(socket);
      socket.on("close", () => this.sockets.delete(socket)).on("error", () => undefined);
    });
    this.server.on("connect", (req, socket: Socket, head) => {
      this.asked.push(`CONNECT ${req.url}`);
      this.credentials.push(req.headers["proxy-authorization"]);
      if (this.silent) return;
      if (this.password && req.headers["proxy-authorization"] !== `Basic ${Buffer.from(this.password).toString("base64")}`) {
        socket.end("HTTP/1.1 407 Proxy Authentication Required\r\n\r\n");
        return;
      }
      // Whatever the name, it is the test server.
      const target = connect(Number(req.url?.split(":").at(-1)), "127.0.0.1", () => {
        socket.write("HTTP/1.1 200 Connection established\r\n\r\n");
        target.write(head);
        target.pipe(socket).pipe(target);
      });
      this.sockets.add(target);
      target.on("error", () => socket.destroy());
    });
  }

  get url(): string {
    return `http://127.0.0.1:${portOf(this.server)}`;
  }

  close(): void {
    for (const socket of this.sockets) socket.destroy();
    this.server.close();
  }
}

let proxy: Proxy;
beforeEach(async () => {
  for (const name of NAMES) delete process.env[name];
  proxy = new Proxy();
  await listen(proxy.server);
});
afterEach(() => {
  for (const name of NAMES) delete process.env[name];
  proxy.close();
});

const to = (url: string, env: Record<string, string>) => proxyFor(new URL(url), env)?.href;
const get = (url: string, timeoutMs?: number) => nodeTransport({ method: "GET", url, headers: { Authorization: `Bearer ${TEST_KEY}` }, timeoutMs });

describe("which proxy", () => {
  it("is the one of the protocol, and the name in lower case wins", () => {
    const env = { HTTPS_PROXY: "http://secure:1", HTTP_PROXY: "http://plain:2" };
    expect(to("https://api.caudals.com/v1", env)).toBe("http://secure:1/");
    expect(to("http://api.caudals.com/v1", env)).toBe("http://plain:2/");
    expect(to("https://api.caudals.com/v1", { ...env, https_proxy: "http://lower:3" })).toBe("http://lower:3/");
    expect(to("https://api.caudals.com/v1", { https_proxy: "proxy.example:3128" })).toBe("http://proxy.example:3128/");
    expect(to("https://api.caudals.com/v1", {})).toBeUndefined();
    expect(to("https://api.caudals.com/v1", { HTTPS_PROXY: " " })).toBeUndefined();
  });

  it("is not HTTP_PROXY in a CGI script, where whoever calls it can set it", () => {
    expect(to("http://a.example", { HTTP_PROXY: "http://evil", REQUEST_METHOD: "GET" })).toBeUndefined();
  });

  it("is none for what NO_PROXY names", () => {
    const direct = (url: string, list: string) => to(url, { HTTPS_PROXY: "http://p", HTTP_PROXY: "http://p", NO_PROXY: list }) === undefined;
    for (const list of ["*", "caudals.com", ".caudals.com", "*.caudals.com", "localhost, API.caudals.com", "localhost api.caudals.com", "api.caudals.com:443"]) expect(direct("https://api.caudals.com/v1", list), list).toBe(true);
    for (const list of ["", ",", "udals.com", "api.caudals.com:8443", "other.com"]) expect(direct("https://api.caudals.com/v1", list), list).toBe(false);
    expect(direct("http://127.0.0.1:4100", "127.0.0.1")).toBe(true);
    expect(direct("http://[::1]:4100", "::1")).toBe(true);
    expect(direct("http://[::1]:4100", "[::1]:4100")).toBe(true);
    expect(direct("http://[::1]:4100", "[::1]:4101")).toBe(false);
  });
});

describe("requests through a proxy", () => {
  it("asks it for an address without TLS, with its user and password", async () => {
    process.env.HTTP_PROXY = proxy.url.replace("//", "//ana:p%40ss@");
    const answer = await get(`${h.api.url}/v1/me`);
    expect(answer.status).toBe(200);
    expect(proxy.asked).toEqual([`GET ${h.api.url}/v1/me`]);
    expect(proxy.credentials).toEqual([`Basic ${Buffer.from("ana:p@ss").toString("base64")}`]);
    expect(h.api.requestsTo("/v1/me")[0].headers.host).toBe(new URL(h.api.url).host);
  });

  it("goes straight there when NO_PROXY says so", async () => {
    process.env.HTTP_PROXY = proxy.url;
    process.env.NO_PROXY = "127.0.0.1";
    expect((await get(`${h.api.url}/v1/me`)).status).toBe(200);
    expect(proxy.asked).toEqual([]);
  });

  it("says what is wrong with the proxy, and never its password", async () => {
    const fails = async (value: string, timeoutMs?: number) => {
      process.env.HTTPS_PROXY = value;
      const err = await get("https://api.caudals.test/v1/me", timeoutMs).then(() => undefined, (e: Error) => e);
      expect(err?.name).toBe("NetworkError");
      expect(err?.message).not.toContain("secret");
      return err?.message;
    };
    const { host } = new URL(proxy.url);
    proxy.password = "ana:right";
    expect(await fails(`http://ana:secret@${host}`)).toBe(`the proxy ${host} refused the connection (407 Proxy Authentication Required)`);
    expect(await fails("http://ana:secret@127.0.0.1:9")).toContain("could not reach the proxy 127.0.0.1:9");
    expect(await fails("socks5://ana:secret@127.0.0.1:9")).toContain("only http and https are supported");
    expect(await fails("http://ana:secret@:::")).toContain("HTTPS_PROXY is not an address");
    proxy.silent = true;
    expect(await fails(`http://ana:secret@${host}`, 100)).toMatch(/did not answer|timed out/);
  });
});

const openssl = (() => {
  try {
    execFileSync("openssl", ["version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
})();

describe.skipIf(!openssl)("a program behind a proxy, with TLS", () => {
  let secure: Server;
  let cert: string;

  beforeAll(async () => {
    const dir = tempDir();
    cert = join(dir, "cert.pem");
    const key = join(dir, "key.pem");
    const config = join(dir, "openssl.cnf");
    writeFileSync(config, "[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n[dn]\nCN=api.caudals.test\n[ext]\nsubjectAltName=DNS:api.caudals.test\nbasicConstraints=critical,CA:TRUE\n");
    execFileSync("openssl", ["req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-config", config, "-keyout", key, "-out", cert], { stdio: "ignore" });
    // The mock API with TLS in front.
    secure = createSecureServer({ key: readFileSync(key), cert: readFileSync(cert) }, (req, res) => {
      req.pipe(httpRequest(h.api.url + req.url, { method: req.method, headers: req.headers }, (answer) => {
        res.writeHead(answer.statusCode ?? 0, answer.headers);
        answer.pipe(res);
      }));
    }) as unknown as Server;
    await listen(secure);
  });
  afterAll(() => {
    secure.closeAllConnections?.();
    secure.close();
  });

  const env = () => ({ CAUDALS_API_KEY: TEST_KEY, CAUDALS_CONFIG: join(tempDir(), "none.json"), CAUDALS_BASE_URL: `https://api.caudals.test:${portOf(secure)}`, HTTPS_PROXY: proxy.url, NODE_EXTRA_CA_CERTS: cert });

  it("sends its traces over one tunnel, checks the certificate and ends", async () => {
    const run = await runProgram(
      `caudals.init({ agent: "patient-agent", autoInstrument: false });
       const answer = caudals.trace(async (q) => q.toUpperCase(), { name: "answer" });
       await answer("one"); await caudals.flush();
       await answer("two");`,
      env(),
    );
    expect(run, run.stderr).toMatchObject({ code: 0, stderr: "" });
    expect(run.ms).toBeLessThan(5_000);
    expect(h.sent("trace").map((t) => t.output)).toEqual(["ONE", "TWO"]);
    expect(proxy.asked).toEqual([`CONNECT api.caudals.test:${portOf(secure)}`]);
  });

  it("does not trust a server because a proxy leads to it", async () => {
    const run = await runCommand(["agents"], { ...env(), NODE_EXTRA_CA_CERTS: undefined });
    expect(run.code).toBe(3);
    expect(run.stderr).toMatch(/self.signed certificate/);
    expect(h.api.requests).toEqual([]);
  });

  it("works for the command line", async () => {
    const run = await runCommand(["agents"], env());
    expect(run, run.stderr).toMatchObject({ code: 0, stderr: "" });
    expect(run.stdout).toContain("patient-agent");
    expect(run.ms).toBeLessThan(5_000);
  });
});
