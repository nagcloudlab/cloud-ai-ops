"""
Example 1 · Simple conversation: two questions to a local LLM
=============================================================

What this shows
---------------
- How an app talks to an LLM: it sends a request (model + messages), and gets
  back a reply plus token usage. Here the model runs on THIS laptop with Ollama,
  so there is no API key, no cost and no data leaving the machine.
- Each call is independent. The model has NO memory between calls.
  Question 2 proves it: the model cannot remember what we said in question 1.

Story: Priya is a customer of NBank (a fictional bank).

Run (inside this folder, with the virtual environment active):
    source .venv/bin/activate
    python 1_simple_conversation.py
"""
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

# ---------------------------------------------------------------------------
# 1. Connect to the model.
#    ChatOllama talks to the Ollama server at http://localhost:11434.
#    temperature=0 → pick the most likely words, so answers are repeatable.
# ---------------------------------------------------------------------------
llm = ChatOllama(model="llama3.2", temperature=0) # HTTP connection to local Ollama server


def ask(question):
    """Send ONE message and print the answer with its token usage."""
    print(f"\nPriya : {question}")

    # The request is a list of messages. Here it holds just one user message.
    reply = llm.invoke([HumanMessage(content=question)]) # Builds the prompt and sends it to the model

    print(f"Model : {reply.content}")
    # usage_metadata = what the call cost: tokens read (input) and tokens written (output).
    usage = reply.usage_metadata
    print(f"        [{usage['input_tokens']} tokens in · {usage['output_tokens']} tokens out]")


print("=" * 70)
print("Example 1 · Two separate questions")
print("=" * 70)

# ---------------------------------------------------------------------------
# 2. Question 1: Priya says who she is, then asks a general question.
#    The model answers from what it learned in training.
# ---------------------------------------------------------------------------
ask("Hi, I'm Priya and I have a savings account with NBank. In one sentence, what is a savings account for?")

# ---------------------------------------------------------------------------
# 3. Question 2: refers back to question 1.
#    This is a NEW request with only this one message in it, so the model
#    has never "heard" Priya's name or her account type.
# ---------------------------------------------------------------------------
ask("What is my name, and which kind of account do I have?")

print("""
What to notice
  • Question 1 is answered well: general knowledge from training.
  • Question 2 fails: every call starts from zero. The model only ever sees
    the messages inside the current request.
  • So how do chat apps "remember"? They resend the earlier messages.
    That is Example 2.
""")
