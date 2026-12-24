"""A plain OpenAI chatbot for Halvia, a fictional digital clinic, traced with
Caudals.

    pip install "caudals[openai]"
    export OPENAI_API_KEY=...       # your OpenAI key
    export CAUDALS_API_KEY=...      # or run `caudals login`
    python openai_chatbot.py
"""

import uuid

from openai import OpenAI

import caudals

SYSTEM_PROMPT = (
    "You are the Patient agent of Halvia, a digital clinic. Answer questions about "
    "appointments and the clinic's services. You never diagnose: for symptoms, offer "
    "a consultation, and for an emergency tell the patient to call 112."
)
MODEL = "gpt-4.1-mini"

# Before the OpenAI client is used: auto-instrumentation patches the library.
caudals.init(agent="patient-agent", environment="development")

# What the agent is made of. A change in the prompt or model shows up in
# Caudals as a new agent version.
caudals.agent_config(
    name="Patient agent",
    channel="web chat",
    framework="openai",
    prompts={"system": SYSTEM_PROMPT},
    models=[{"provider": "openai", "name": MODEL, "role": "main"}],
)

client = OpenAI()


def ask_model(messages):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
        temperature=0.2,
    )
    return completion.choices[0].message.content


def main():
    conversation = "conv-%s" % uuid.uuid4().hex[:8]
    messages = []
    print("Halvia Patient agent. Empty line to quit.")
    # A session groups the turns of one conversation.
    with caudals.session(conversation, user_id="patient-0042"):
        while True:
            question = input("> ").strip()
            if not question:
                break
            messages.append({"role": "user", "content": question})
            # One trace per turn; the OpenAI call inside becomes its llm span.
            with caudals.trace(name="answer", input=question) as turn:
                reply = ask_model(messages)
                turn.set_output(reply)
            messages.append({"role": "assistant", "content": reply})
            print(reply)
            rating = input("Helpful? [y/n/enter to skip] ").strip().lower()
            if rating in ("y", "n"):
                caudals.feedback(turn.id, score=1 if rating == "y" else 0, source="end_user")
    caudals.shutdown()  # sends what is still queued


if __name__ == "__main__":
    main()
