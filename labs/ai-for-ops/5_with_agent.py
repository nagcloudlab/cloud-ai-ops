"""
Example 5 · With an agent: let the model act
============================================

The problem
-----------
"Block my card" needs an ACTION, not a sentence. A model alone can only write text.

Agent = an LLM that uses tools in a loop to reach a goal
    Tools  functions it may call (each has a name, a description and inputs)
    Loop   think → act (call a tool) → observe (read the result) → repeat or answer
    Goal   finish a task, not just answer

Important: the model never touches the card system. It only ASKS for a tool call;
OUR code runs the function and hands the result back.

Model: llama3.2, the same small model as examples 1-4. Watch whether it manages
the two-step task. That is the point: model choice matters for agents.

Tools in this demo
    search_policy(query)          RAG over data/nbank_policy.md (Example 4, as a tool)
    get_cards(customer)           read Priya's cards from the (fake) card system
    block_card(card_id, reason)   block a card in the (fake) card system

Run:
    python 5_with_agent.py
"""
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter


MAX_STEPS = 6          # control: a step limit per run, so the agent can never loop forever

# The model that plans and calls the tools. We use the same small model as examples 1-4,
# and that is the lesson: answering a question needs ONE tool call, but blocking a card
# needs a PLAN (first find the card, then block it). Small models often get this wrong:
#   llama3.2     (3B)  calls block_card with an EMPTY card id: nothing is blocked
#   llama3.1:8b  (8B)  reads the cards, then SAYS "blocked" without calling block_card
# So: test candidate models on your real task, and check the outcome, not the agent's words.
AGENT_MODEL = "llama3.2"

# ---------------------------------------------------------------------------
# A fake card system. In real life this would be NBank's card API.
# ---------------------------------------------------------------------------
CARD_SYSTEM = {
    "Priya": [
        {"card_id": "••42", "type": "debit", "status": "active"},
        {"card_id": "••17", "type": "credit", "status": "active"},
    ],
}

# ---------------------------------------------------------------------------
# The policy index, exactly as in Example 4 (one chunk per section).
# ---------------------------------------------------------------------------
document = (Path(__file__).parent / "data" / "nbank_policy.md").read_text(encoding="utf-8")
chunks = [c for c in MarkdownHeaderTextSplitter([("##", "section")]).split_text(document)
          if "section" in c.metadata]
store = InMemoryVectorStore.from_documents(chunks, embedding=OllamaEmbeddings(model="nomic-embed-text"))


# ---------------------------------------------------------------------------
# TOOLS. The @tool decorator turns a Python function into a tool definition:
# its name, its docstring (the description the MODEL reads) and its typed inputs.
# Write the docstring for the model: say when to use the tool.
# ---------------------------------------------------------------------------

@tool
def search_policy(query: str) -> str:
    """Search the NBank policy handbook. Use for questions about limits, fees, cards or accounts."""
    hits = store.similarity_search(query, k=2)
    return "\n\n".join(f"[{d.metadata['section']}] {d.page_content}" for d in hits)


@tool
def get_cards(customer: str) -> str:
    """List a customer's cards with their card_id, type (debit or credit) and status."""
    return str(CARD_SYSTEM.get(customer, []))


@tool
def block_card(card_id: str, reason: str) -> str:
    """Block one card permanently. Use only after finding the right card_id with get_cards."""
    for cards in CARD_SYSTEM.values():
        for card in cards:
            if card["card_id"] == card_id:
                card["status"] = f"blocked ({reason})"
                return f"Card {card_id} is now blocked. Reason: {reason}."
    return f"No card with id {card_id} was found."


TOOLS = {t.name: t for t in (search_policy, get_cards, block_card)}

# bind_tools sends the tool definitions with every request, so the model knows
# which tools exist and can reply with a tool call instead of text.
llm = ChatOllama(model=AGENT_MODEL, temperature=0).bind_tools(list(TOOLS.values()))

SYSTEM = SystemMessage(content=(
    "You are NBank's customer agent. The customer is Priya. "
    "Use the tools to look up facts and to take actions; never invent card ids or amounts. "
    "When the task is done, reply to Priya in one or two sentences."
))


def run_agent(request):
    """The agent loop: think → act → observe, until the model answers or the step limit is hit."""
    print("\n" + "=" * 70)
    print(f"Priya : {request}")
    print("=" * 70)
    messages = [SYSTEM, HumanMessage(content=request)]

    for step in range(1, MAX_STEPS + 1):
        # THINK: the model reads everything so far and decides the next step.
        reply = llm.invoke(messages)
        messages.append(reply)

        if not reply.tool_calls:
            # No tool requested → the model is giving its final answer.
            print(f"\nAgent : {reply.content}")
            return

        for call in reply.tool_calls:
            # ACT: the model asked for a tool. OUR code runs it.
            print(f"\n  step {step} · act     → {call['name']}({call['args']})")
            result = TOOLS[call["name"]].invoke(call["args"])
            # OBSERVE: hand the result back to the model as a ToolMessage.
            print(f"  step {step} · observe ← {str(result)[:110]}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    print(f"\nStopped: reached the limit of {MAX_STEPS} steps.")


# ---------------------------------------------------------------------------
# Task 1: an ACTION. The agent must find the right card, then block it.
# ---------------------------------------------------------------------------
run_agent("I lost my debit card. Please block it.")
print("\nCard system now:", CARD_SYSTEM["Priya"])

# CHECK THE OUTCOME. Never trust the agent's words: look at the system it acted on.
debit = next(c for c in CARD_SYSTEM["Priya"] if c["type"] == "debit")
blocked = debit["status"].startswith("blocked")
print(f"Check  : is the debit card {debit['card_id']} really blocked?  {'YES' if blocked else 'NO, it is still ' + debit['status']}")

# ---------------------------------------------------------------------------
# Task 2: a QUESTION. The agent decides on its own to use the RAG tool.
# ---------------------------------------------------------------------------
# Uncomment the next line to run it.
# run_agent("How much money can I transfer per day from my savings account?")

print("""
What to notice
  • Blocking the card (an action) needs a plan: get_cards to find the debit card, THEN block_card.
    Look at the steps and at the Check line. Did the small model really block the card?
    It may call block_card with an empty id, or say "done" without doing it.
  • Now try a question: uncomment the run_agent line under Task 2. The agent picks
    the search_policy tool by itself. RAG became one of its tools. One call is easy.
  • The agent's reply is not proof. Check the system it acted on (here, the card system;
    in real life, logs and audit trails).
  • Choosing a model for an agent: test candidates on YOUR task, several times, and
    measure whether the outcome is right. Bigger or tool-trained models plan better,
    but cost more and run slower. See README.md, "Choosing a model for agents".
  • The model only asked; our Python code decided whether and how to run each tool.
    Real agents need controls: approval for risky tools, a step limit (MAX_STEPS),
    a budget, least privilege per tool.
""")
