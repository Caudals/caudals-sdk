// A plain OpenAI chatbot for Halvia's Patient agent, traced with Caudals: one trace per
// answer, one session per conversation, and the patient's thumbs up or down as feedback.
//
//   npm install caudals openai
//   CAUDALS_API_KEY=... OPENAI_API_KEY=... node openai-chatbot.mjs

import { randomUUID } from "node:crypto";
import { createInterface } from "node:readline/promises";
import OpenAI from "openai";
import caudals, { feedback, getCurrentTraceId, session, trace } from "caudals";
import { MODEL, SYSTEM_PROMPT } from "./halvia.mjs";

caudals.init({ agent: "patient-agent", environment: "development" });
// In an ES module app the provider SDKs are patched asynchronously: wait once before the first call.
await caudals.ready();
caudals.agentConfig({ name: "Patient agent", channel: "chat", prompts: SYSTEM_PROMPT, models: [MODEL] });

const openai = new OpenAI();

const answer = trace(
  { name: "answer", mapInput: (messages) => messages.at(-1), mapOutput: (reply) => reply.text },
  async (messages) => {
    const completion = await openai.chat.completions.create({
      model: MODEL,
      messages: [{ role: "system", content: SYSTEM_PROMPT }, ...messages],
    });
    return { text: completion.choices[0].message.content ?? "", traceId: getCurrentTraceId() };
  },
);

const terminal = createInterface({ input: process.stdin, output: process.stdout });
const conversation = { id: `conv-${randomUUID()}`, messages: [] };
console.log("Ask Halvia's patient assistant something (an empty line ends the chat).");

await session({ id: conversation.id, userId: "patient-88" }, async () => {
  for (;;) {
    const question = (await terminal.question("> ")).trim();
    if (!question) break;
    conversation.messages.push({ role: "user", content: question });
    const reply = await answer(conversation.messages);
    conversation.messages.push({ role: "assistant", content: reply.text });
    console.log(reply.text);
    const rating = (await terminal.question("Was this helpful? [y/n, enter to skip] ")).trim().toLowerCase();
    if (rating === "y" || rating === "n") feedback({ traceId: reply.traceId, score: rating === "y" });
  }
});

terminal.close();
await caudals.shutdown();
