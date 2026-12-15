"""
Example 3 · Without RAG: the model does not know our facts
==========================================================

What this shows
---------------
NBank's policies live in ONE document: data/nbank_policy.md. The model was never
trained on it. Asked about NBank's limits and fees, the model either says it
does not know or, worse, invents a fluent, believable, WRONG answer.

We ask the same questions again in Example 4 (with RAG) so the class can compare.

The correct answers (from data/nbank_policy.md):
    daily transfer limit, savings account   → ₹25,000            (section TL-04)
    lost debit card                         → block in app, 1800-555-0100, SMS to 56767 (CD-01)
    international transfer fee              → ₹500 per transfer  (TL-03)

Run:
    python 3_without_rag.py
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2", temperature=0)

# The SAME three questions are used in Example 4.
QUESTIONS = [
    "What is my daily transfer limit on a savings account?",
    "I lost my debit card. What should I do?",
    "How much does an international transfer cost?",
]

# The system message tells the model it works for NBank, but gives it NO policy facts.
SYSTEM = SystemMessage(content="You are NBank's customer assistant. Answer the customer's question briefly.")

print("=" * 70)
print("Example 3 · NBank questions, no documents")
print("=" * 70)

for question in QUESTIONS:
    reply = llm.invoke([SYSTEM, HumanMessage(content=question)])
    print(f"\nPriya : {question}")
    print(f"NBank : {reply.content}")
    print(f"        [{reply.usage_metadata['input_tokens']} tokens read]")

print("""
Compare with the real policy in data/nbank_policy.md:
    daily transfer limit (savings)   ₹25,000 per day
    lost debit card                  block in app / 1800-555-0100 / SMS "BLOCK <last 4>" to 56767
    international transfer fee       ₹500 per transfer

What to notice
  • The model sounds confident and polite, and still gives generic or wrong numbers.
  • Nothing raises an error. A wrong answer looks exactly like a right one.
  • The fix is not a bigger model. The fix is to LOOK UP the facts and put them
    in the prompt: Retrieval-Augmented Generation. That is Example 4.
""")
