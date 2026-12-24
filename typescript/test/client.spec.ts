import { describe, expect, it } from "vitest";
import { CaudalsAPIError, CaudalsClient, CaudalsError } from "../src/index.js";
import { TEST_KEY, setupHarness } from "./helpers.js";

const h = setupHarness();

function client(apiKey = TEST_KEY) {
  return new CaudalsClient({ apiKey, baseUrl: h.api.url, retry: { sleep: async (ms) => void h.sleeps.push(ms) } });
}

describe("REST client", () => {
  it("follows pagination to the end", async () => {
    const cases = await client().listCases("4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c");
    expect(cases.map((c) => c.key)).toEqual(["C-101", "C-102", "C-112", "C-130"]);
    const pages = h.api.requestsTo("/v1/datasets/4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c/cases");
    expect(pages).toHaveLength(2);
    expect(pages[1].query.cursor).toBeTruthy();
  });

  it("finds a dataset by name with its agent", async () => {
    const dataset = await client().resolveDataset("Patient safety", "patient-agent");
    expect(dataset.id).toBe("4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c");
    await expect(client().resolveDataset("Patient safety")).rejects.toBeInstanceOf(CaudalsError);
    await expect(client().resolveDataset("Nope", "patient-agent")).rejects.toMatchObject({ status: 404 });
  });

  it("reuses the Idempotency-Key across retries of a write", async () => {
    h.api.failNext("/v1/evaluations", 503, { times: 2 });
    const evaluation = await client().createEvaluation({
      agent: "patient-agent",
      dataset: "4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c",
      mode: "remote",
    });
    expect(evaluation.status).toBe("queued");
    const posts = h.api.requestsTo("/v1/evaluations", "POST");
    expect(posts).toHaveLength(3);
    const keys = new Set(posts.map((p) => p.headers["idempotency-key"]));
    expect(keys.size).toBe(1);
    expect([...keys][0]).toMatch(/^[0-9a-f-]{36}$/);
    expect(h.sleeps).toEqual([500, 1000]);
  });

  it("does not retry a 400 and reports the API error", async () => {
    h.api.failNext("/v1/evaluations", 400);
    const err = await client()
      .createEvaluation({ agent: "patient-agent", dataset: "4f5a6b7c-8d9e-4f0a-1b2c-3d4e5f6a7b8c", mode: "remote" })
      .catch((e: unknown) => e);
    expect(err).toBeInstanceOf(CaudalsAPIError);
    expect(err).toMatchObject({ status: 400, code: "invalid_request" });
    expect((err as CaudalsAPIError).requestId).toMatch(/^req_/);
    expect(h.api.requestsTo("/v1/evaluations", "POST")).toHaveLength(1);
  });

  it("reports a refused key", async () => {
    await expect(client("caudals_sk_live_wrong").me()).rejects.toMatchObject({ status: 401, code: "unauthenticated" });
  });

  it("needs a key", async () => {
    const savedConfig = process.env.CAUDALS_CONFIG;
    await expect(new CaudalsClient({ baseUrl: h.api.url }).me()).rejects.toThrow(/No API key/);
    expect(savedConfig).toBeTruthy();
  });

  it("reaches the API through the network", async () => {
    await expect(new CaudalsClient({ apiKey: TEST_KEY, baseUrl: "http://127.0.0.1:9", retry: { sleep: async () => undefined } }).me()).rejects.toThrow(
      /Could not reach/,
    );
  });
});
