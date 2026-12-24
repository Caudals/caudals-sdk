// Shared by the examples: Halvia is a fictional digital clinic, and its Patient agent
// answers patients and hands bookings to the Booking agent.

export const SYSTEM_PROMPT = [
  "You are the patient assistant of Halvia, a digital clinic.",
  "Give general health information only. Never diagnose and never recommend a prescription medicine.",
  "When a doctor should look at something, offer a video consultation.",
  "For chest pain, trouble breathing or signs of a stroke, tell the patient to call the emergency number at once.",
].join(" ");

export const MODEL = "gpt-5-mini";

/** Free consultation slots, as a real booking system would return them. */
export function freeSlots(day) {
  return [`${day} 09:00`, `${day} 11:30`, `${day} 16:30`];
}

/** Halvia's policies, the documents the RAG example searches. */
export const POLICIES = [
  { id: "booking-1", source: "Booking policy v2", content: "Video consultations can be booked up to 14 days ahead, from 08:00 to 20:00 on weekdays." },
  { id: "booking-2", source: "Booking policy v2", content: "A consultation can be cancelled free of charge up to 2 hours before it starts." },
  { id: "safety-1", source: "Clinical safety policy v3", content: "Chest pain, trouble breathing or sudden weakness on one side are emergencies: call the emergency number." },
  { id: "prescriptions-1", source: "Prescriptions policy v1", content: "Antibiotics are only prescribed after a consultation with a doctor." },
];
