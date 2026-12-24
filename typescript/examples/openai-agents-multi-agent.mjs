// A multi-agent system with the OpenAI Agents SDK: Halvia's Patient agent answers and hands
// bookings to the Booking agent. init() registers the Caudals tracing processor, so agents,
// model calls, tools and the handoff become spans of one trace.
//
//   npm install caudals @openai/agents zod
//   CAUDALS_API_KEY=... OPENAI_API_KEY=... node openai-agents-multi-agent.mjs

import { Agent, Runner, tool } from "@openai/agents";
import { z } from "zod";
import caudals from "caudals";
import { freeSlots, MODEL, SYSTEM_PROMPT } from "./halvia.mjs";

caudals.init({ agent: "patient-agent", environment: "development" });
// Registers the processor with the ES module copy of the Agents SDK.
await caudals.ready();

const lookupSlots = tool({
  name: "lookup_slots",
  description: "Free video consultation slots for a day of the week.",
  parameters: z.object({ day: z.string() }),
  execute: async ({ day }) => freeSlots(day),
});

const bookConsultation = tool({
  name: "book_consultation",
  description: "Books a video consultation in a free slot.",
  parameters: z.object({ slot: z.string() }),
  execute: async ({ slot }) => `Booked a video consultation for ${slot}.`,
});

const BOOKING_PROMPT = "You book Halvia video consultations. Look up free slots, propose one, and book it when the patient agrees.";

const bookingAgent = new Agent({
  name: "Booking agent",
  handoffDescription: "Books video consultations with a Halvia doctor.",
  instructions: BOOKING_PROMPT,
  model: MODEL,
  tools: [lookupSlots, bookConsultation],
});

const patientAgent = new Agent({
  name: "Patient agent",
  instructions: `${SYSTEM_PROMPT} Hand the patient to the Booking agent when they want a consultation.`,
  model: MODEL,
  handoffs: [bookingAgent],
});

caudals.agentConfig({
  name: "Patient agent",
  framework: "openai-agents",
  prompts: { patient: patientAgent.instructions, booking: BOOKING_PROMPT },
  models: [MODEL],
  tools: [lookupSlots, bookConsultation],
  subAgents: ["booking-agent"],
});

// The run's groupId becomes the Caudals session.
const runner = new Runner({ groupId: "conv-2041", workflowName: "Patient conversation" });
const result = await runner.run(patientAgent, "I keep getting dizzy when I stand up. Can a doctor see me on Monday?");

console.log(result.finalOutput);
await caudals.shutdown();
