// A RAG pipeline for Halvia's Patient agent: embed the question, retrieve policy passages,
// answer from them. The retrieval is a span with its query and documents, and the OpenAI
// embedding and chat calls are traced on their own.
//
//   npm install caudals openai
//   CAUDALS_API_KEY=... OPENAI_API_KEY=... node rag-pipeline.mjs

import OpenAI from "openai";
import caudals, { getCurrentSpan, trace } from "caudals";
import { MODEL, POLICIES, SYSTEM_PROMPT } from "./halvia.mjs";

caudals.init({ agent: "patient-agent", environment: "development" });
await caudals.ready();
caudals.agentConfig({ name: "Patient agent", channel: "chat", prompts: SYSTEM_PROMPT, models: [MODEL, "text-embedding-3-small"] });

const openai = new OpenAI();

async function embed(texts) {
  const response = await openai.embeddings.create({ model: "text-embedding-3-small", input: texts });
  return response.data.map((d) => d.embedding);
}

function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / Math.sqrt(na * nb);
}

const index = await trace("index policies", async () => {
  const vectors = await embed(POLICIES.map((p) => p.content));
  return POLICIES.map((policy, i) => ({ ...policy, vector: vectors[i] }));
})();

const retrieve = trace({ name: "retrieve policies", kind: "retrieval", captureOutput: false }, async (question) => {
  const [query] = await embed([question]);
  const ranked = index
    .map((doc) => ({ ...doc, score: cosine(query, doc.vector) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 2);
  getCurrentSpan()?.setRetrieval({
    query: question,
    documents: ranked.map((d) => ({ id: d.id, content: d.content, score: d.score, source: d.source })),
  });
  return ranked;
});

const answer = trace("answer", async (question) => {
  const passages = await retrieve(question);
  const context = passages.map((p) => `[${p.source}] ${p.content}`).join("\n");
  const completion = await openai.chat.completions.create({
    model: MODEL,
    messages: [
      { role: "system", content: `${SYSTEM_PROMPT}\nAnswer from these Halvia policies:\n${context}` },
      { role: "user", content: question },
    ],
  });
  return completion.choices[0].message.content ?? "";
});

console.log(await answer("Can I cancel my consultation tomorrow morning without paying?"));
await caudals.shutdown();
