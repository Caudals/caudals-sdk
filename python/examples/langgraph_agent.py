"""A LangGraph agent for Halvia (a fictional digital clinic) that books
consultations with a tool, traced with Caudals. LangGraph runs need no
callbacks: `caudals.init()` registers a handler for every LangChain run.

    pip install "caudals[langgraph]" langchain-openai
    export OPENAI_API_KEY=...
    export CAUDALS_API_KEY=...
    python langgraph_agent.py
"""

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

import caudals

caudals.init(agent="patient-agent", environment="development")

SLOTS = {"cardiology": ["Tuesday 10:00", "Thursday 16:30"], "dermatology": ["Monday 9:15"]}


@tool
def find_slots(specialty: str) -> list:
    """Free consultation slots for a specialty."""
    return SLOTS.get(specialty.lower(), [])


@tool
def book_consultation(specialty: str, slot: str) -> str:
    """Book a consultation in a free slot."""
    if slot not in SLOTS.get(specialty.lower(), []):
        return "That slot is not free."
    return "Booked %s on %s. Reference HAL-%d." % (specialty, slot, abs(hash(slot)) % 10000)


tools = [find_slots, book_consultation]
model = ChatOpenAI(model="gpt-4.1-mini", temperature=0).bind_tools(tools)


def agent(state: MessagesState):
    system = {"role": "system", "content": "You are Halvia's Patient agent. You book consultations; you never diagnose."}
    return {"messages": [model.invoke([system, *state["messages"]])]}


def route(state: MessagesState):
    return "tools" if state["messages"][-1].tool_calls else END


graph = StateGraph(MessagesState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", route)
graph.add_edge("tools", "agent")
app = graph.compile(name="patient-graph")

if __name__ == "__main__":
    # thread_id becomes the Caudals session: one conversation, many traces
    config = {"configurable": {"thread_id": "conv-2041"}, "metadata": {"user_id": "patient-0042"}}
    result = app.invoke({"messages": [HumanMessage("I'd like a cardiology appointment this week.")]}, config=config)
    print(result["messages"][-1].content)
    caudals.shutdown()
