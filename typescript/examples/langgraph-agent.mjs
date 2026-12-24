// A LangGraph agent for Halvia's Patient agent: a model that looks up free slots and books a
// consultation. The callback handler turns the graph's nodes, model calls and tools into
// spans, and the LangGraph thread becomes the Caudals session.
//
//   npm install caudals @langchain/langgraph @langchain/core @langchain/openai zod
//   CAUDALS_API_KEY=... OPENAI_API_KEY=... node langgraph-agent.mjs

import { tool } from "@langchain/core/tools";
import { END, MessagesAnnotation, START, StateGraph } from "@langchain/langgraph";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import { ChatOpenAI } from "@langchain/openai";
import { z } from "zod";
import caudals, { CaudalsCallbackHandler } from "caudals";
import { freeSlots, MODEL, SYSTEM_PROMPT } from "./halvia.mjs";

caudals.init({ agent: "patient-agent", environment: "development" });

const lookupSlots = tool(async ({ day }) => JSON.stringify(freeSlots(day)), {
  name: "lookup_slots",
  description: "Free video consultation slots for a day of the week.",
  schema: z.object({ day: z.string().describe("A day of the week, such as monday") }),
});

const bookConsultation = tool(async ({ slot }) => `Booked a video consultation for ${slot}.`, {
  name: "book_consultation",
  description: "Books a video consultation in a free slot.",
  schema: z.object({ slot: z.string().describe("A slot returned by lookup_slots") }),
});

const tools = [lookupSlots, bookConsultation];
const model = new ChatOpenAI({ model: MODEL }).bindTools(tools);

const graph = new StateGraph(MessagesAnnotation)
  .addNode("agent", async (state) => ({
    messages: [await model.invoke([{ role: "system", content: SYSTEM_PROMPT }, ...state.messages])],
  }))
  .addNode("tools", new ToolNode(tools))
  .addEdge(START, "agent")
  .addConditionalEdges("agent", toolsCondition, ["tools", END])
  .addEdge("tools", "agent")
  .compile();

caudals.agentConfig({ name: "Patient agent", framework: "langgraph", prompts: SYSTEM_PROMPT, models: [MODEL], tools });

const result = await graph.invoke(
  { messages: [{ role: "user", content: "Can I book a video consultation for Monday morning? My back hurts." }] },
  { configurable: { thread_id: "conv-2041" }, callbacks: [new CaudalsCallbackHandler()] },
);

console.log(result.messages.at(-1).content);
await caudals.shutdown();
