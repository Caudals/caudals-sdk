"""A small retrieval-augmented answer for Halvia (a fictional digital clinic):
a keyword search over the clinic's articles, then an OpenAI call. The search
is recorded by hand as a retrieval span, so Caudals can show which documents
each answer used.

    pip install "caudals[openai]"
    export OPENAI_API_KEY=...
    export CAUDALS_API_KEY=...
    python rag_pipeline.py
"""

from openai import OpenAI

import caudals

caudals.init(agent="patient-agent", environment="development")
client = OpenAI()

ARTICLES = [
    {"id": "art-12", "source": "help/booking.md", "content": "Consultations can be booked online or by phone, up to 30 days ahead."},
    {"id": "art-31", "source": "help/cancellations.md", "content": "Cancel at least 24 hours before the consultation to avoid a fee."},
    {"id": "art-44", "source": "help/insurance.md", "content": "Halvia works with most private insurers. Bring your insurance card."},
]


def search(query, k=2):
    words = set(query.lower().split())
    scored = [(len(words & set(a["content"].lower().split())), a) for a in ARTICLES]
    return [dict(a, score=s) for s, a in sorted(scored, key=lambda x: -x[0])[:k] if s]


@caudals.trace(name="answer")
def answer(question):
    with caudals.span(kind="retrieval", name="search_articles") as retrieval:
        documents = search(question)
        retrieval.set_retrieval(query=question, documents=documents)
    context = "\n".join("[%s] %s" % (d["id"], d["content"]) for d in documents)
    completion = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": "Answer only from Halvia's articles below and cite their ids.\n" + context},
            {"role": "user", "content": question},
        ],
    )
    return completion.choices[0].message.content


if __name__ == "__main__":
    print(answer("Can I cancel a consultation the day before?"))
    caudals.shutdown()
