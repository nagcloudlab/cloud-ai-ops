# NBank assistant: five LLM examples

Five short Python programs that show, step by step, how an AI assistant works.
They follow Priya, a customer of NBank (a fictional bank), from a plain question to an agent that blocks her card.

Everything runs **on your own machine** with [Ollama](https://ollama.com).
No API key, no cost, and no data leaves the machine. All data is made up for training.

| # | File | What it shows |
|---|------|---------------|
| 1 | `1_simple_conversation.py` | Each call starts from zero: the model has no memory |
| 2 | `2_context_conversation.py` | "Memory" is the history, resent on every call; tokens grow each turn |
| 3 | `3_without_rag.py` | The model does not know NBank's policies, and may invent answers |
| 4 | `4_with_rag.py` | RAG: chunk, embed, retrieve, then answer from the policy |
| 5 | `5_with_agent.py` | An agent: the model calls tools in a loop to block Priya's card, and why model choice matters |

---

## What you need

- Ubuntu 22.04 or later (macOS and Windows work too)
- 4 CPUs, 16 GB RAM, about 5 GB free disk. No GPU needed.
- Python 3.9 or later
- Internet access, once, to install Ollama and download the models

---

## Set up (once, about 15 minutes)

**1. Install Ollama**

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

On macOS or Windows, download the installer from ollama.com instead.

**2. Download the two models**

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

| Model | Size | Used by | Job |
|-------|------|---------|-----|
| `llama3.2` | 2.0 GB | examples 1–5 | writes the answers, and plans as the agent |
| `nomic-embed-text` | 0.3 GB | examples 4–5 | turns text into vectors (embeddings) |

Check they are there:

```bash
ollama list
```

**3. Create the Python environment**

On Ubuntu, install the venv package first if you do not have it:

```bash
sudo apt install -y python3-venv
```

Then, inside this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

---

## Run the examples

Inside this folder, with the environment active (`source .venv/bin/activate`), run them in order:

```bash
python 1_simple_conversation.py
python 2_context_conversation.py
python 3_without_rag.py
python 4_with_rag.py
python 5_with_agent.py
```

Each one prints the conversation, then a short **What to notice** section. Read it.

On a 4-CPU machine, each example takes under a minute.

---

## What you should see

| Example | Look for |
|---------|----------|
| 1 | The model answers Priya's first question, then cannot tell her name or account type |
| 2 | Now it remembers. "tokens read" grows on every turn |
| 3 | No real limits or fees. It may invent a phone number or website that looks real |
| 4 | Exact answers: ₹25,000 a day, ₹500 per international transfer. With section TL-04 removed, "I don't know" |
| 5 | The action (block the card) usually goes wrong: read the steps and the **Check** line. Then uncomment the last `run_agent(...)` line: the question (transfer limit) is answered with ₹25,000 |

Answers can differ a little between runs and machines. The point of each example stays the same.

---

## Try it yourself

- **Example 1–2:** change Priya's questions. Ask something that depends on an earlier answer.
- **Example 3–4:** add your own question to `QUESTIONS`, for example "What is the ATM withdrawal limit on a Platinum card?" Compare the two examples.
- **Example 4:** edit `data/nbank_policy.md` (change ₹25,000 to ₹30,000) and run again. The answer follows the document, not the model.
- **Example 5:** if your machine has room, `ollama pull llama3.1:8b`, set `AGENT_MODEL = "llama3.1:8b"` and compare. See the next section.

---

## Choosing a model for agents

Answering a question needs **one** tool call. Taking an action needs a **plan**:
to block Priya's card, the agent must first call `get_cards` to find the debit card's id, and only then call `block_card` with that id.

We ran example 5 several times with different models on the same machine:

| Model | Size | "Block my debit card" | "What is my transfer limit?" |
|-------|------|------------------------|------------------------------|
| `llama3.2` | 3B | Calls `block_card` with an **empty** card id. Nothing is blocked | ₹25,000, correct |
| `llama3.1:8b` | 8B | Reads the cards, then **says** "I have blocked your debit card" without calling `block_card`. The card is still active | ₹25,000, correct |
| `qwen2.5:7b` | 7B | `get_cards`, then `block_card` on ••42. Card blocked, credit card untouched | ₹25,000, correct |

What this teaches:

- **Every model passed the easy task.** A demo with one question proves little. Test the hardest task the agent must do.
- **An agent's words are not proof.** `llama3.1:8b` reported success and did nothing. Always check the outcome in the system it acted on: here the **Check** line, in real life logs and audit trails.
- **Size is not the whole story.** The 7B model trained for tool use beat the 8B general model. Compare candidates on your real task, several runs each, and count how often the outcome is right.
- **The trade-off is cost and speed.** Better planners are usually bigger and slower. Pick the smallest model that reliably gets the outcome right, and keep controls around it: approval for risky actions, step limits, least privilege.

---

## If something goes wrong

| Message | Fix |
|---------|-----|
| `Connection refused` or `Failed to connect to Ollama` | Ollama is not running. Start it with `ollama serve` in another terminal |
| `model "..." not found` | Download it: `ollama pull <model name>` |
| `ModuleNotFoundError: No module named 'langchain_ollama'` | The environment is not active. Run `source .venv/bin/activate`, then `pip install -r requirements.txt` |
| `NotOpenSSLWarning` printed at the start | Harmless. To hide it, run `python -W ignore <file>` |
| Example 5 does not block the card | Expected with a small model. That is the lesson: see [Choosing a model for agents](#choosing-a-model-for-agents) |

---

## Files

```
1_simple_conversation.py    ... 5_with_agent.py   the five examples
data/nbank_policy.md        NBank's policy handbook (fictional): the source for RAG
requirements.txt            Python packages
```
