"""A multi-agent system for Halvia (a fictional digital clinic) built with the
OpenAI Agents SDK: a triage agent hands off to a booking agent or a clinical
information agent. Caudals records each agent, each handoff and each tool
call as spans of one trace.

    pip install "caudals[openai-agents]"
    export OPENAI_API_KEY=...
    export CAUDALS_API_KEY=...
    python openai_agents_multi_agent.py

Caudals adds itself as a trace processor, so the Agents SDK's tracing must
stay on (it is on unless OPENAI_AGENTS_DISABLE_TRACING is set). The SDK's own
exporter to OpenAI keeps working next to it.
"""

from agents import Agent, RunConfig, Runner, function_tool

import caudals

caudals.init(agent="patient-agent", environment="development")


@function_tool
def find_slots(specialty: str) -> list:
    """Free consultation slots for a specialty."""
    return {"cardiology": ["Tuesday 10:00"], "dermatology": ["Monday 9:15"]}.get(specialty.lower(), [])


@function_tool
def clinic_hours(site: str) -> str:
    """Opening hours of a Halvia site."""
    return "Monday to Friday, 8:00 to 20:00."


booking = Agent(
    name="Booking",
    instructions="You book Halvia consultations. Offer free slots and confirm the one the patient picks.",
    tools=[find_slots],
)
information = Agent(
    name="Clinic information",
    instructions="You answer questions about Halvia's sites and services. You never diagnose.",
    tools=[clinic_hours],
)
triage = Agent(
    name="Triage",
    instructions=(
        "You are the first contact of Halvia's Patient agent. Hand off to Booking for appointments and to "
        "Clinic information for questions about the clinic. For an emergency, tell the patient to call 112."
    ),
    handoffs=[booking, information],
)

if __name__ == "__main__":
    # group_id becomes the Caudals session
    result = Runner.run_sync(triage, "Can I see a cardiologist this week?", run_config=RunConfig(group_id="conv-3307"))
    print(result.final_output)
    caudals.shutdown()
