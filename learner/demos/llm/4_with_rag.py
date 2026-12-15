"""
Example 4 · With RAG: look the facts up, then answer
====================================================

RAG = Retrieval-Augmented Generation
    Retrieval   find the relevant text in our documents
    Augmented   add that text to the prompt
    Generation  the model answers from it

Two pipelines:

    PART 1 · INGEST (once, e.g. nightly)
        one document → chunks (one per section) → embeddings → vector store

    PART 2 · QUERY (every question)
        question → embedding → most similar chunks → prompt + chunks → LLM → answer

At the end we "remove one page from the book" (section TL-04) and ask again,
to show what happens when the index is missing a document.

Needs the embedding model once:   ollama pull nomic-embed-text

Run:
    python 4_with_rag.py
"""
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

llm = ChatOllama(model="llama3.2", temperature=0)                 # writes the answers
embeddings = OllamaEmbeddings(model="nomic-embed-text")            # turns text into vectors

QUESTIONS = [                                                      # same as Example 3
    "What is my daily transfer limit on a savings account?",
    "I lost my debit card. What should I do?",
    "How much does an international transfer cost?",
]

# ===========================================================================
# PART 1 · INGEST
# ===========================================================================
print("=" * 70 + "\nPART 1 · Ingest: document → chunks → embeddings → vector store\n" + "=" * 70)

# ---------------------------------------------------------------------------
# 1. LOAD the one document.
# ---------------------------------------------------------------------------
document = (Path(__file__).parent / "data" / "nbank_policy.md").read_text(encoding="utf-8")
print(f"\n1 · Loaded data/nbank_policy.md: {len(document.split())} words")

# ---------------------------------------------------------------------------
# 2. CHUNK: cut the document into pieces, one per section.
#    The handbook uses Markdown headings ("## TL-04 · Transfer limits"), so we split
#    on them. Each chunk keeps its heading as metadata, so we can cite the source.
#    Small chunks mean only the relevant text goes into the prompt.
# ---------------------------------------------------------------------------
splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("##", "section")])
chunks = [c for c in splitter.split_text(document) if "section" in c.metadata]  # skip the intro
print(f"\n2 · Split into {len(chunks)} chunks:")
for c in chunks:
    print(f"      {c.metadata['section']:40s} ~{len(c.page_content) // 4} tokens")

# ---------------------------------------------------------------------------
# 3. EMBED: turn each chunk into a vector (a list of numbers that captures meaning).
#    Texts with similar meaning get similar vectors, even with different words.
# ---------------------------------------------------------------------------
sample = embeddings.embed_query(chunks[3].page_content)
print(f"\n3 · Each chunk becomes a vector of {len(sample)} numbers, e.g. TL-04 starts "
      f"{[round(x, 3) for x in sample[:5]]} ...")

# ---------------------------------------------------------------------------
# 4. STORE: put (chunk, vector) pairs in a vector store, ready to search.
#    InMemoryVectorStore keeps them in RAM. Production systems use a vector database
#    (Chroma, FAISS, pgvector, Pinecone...) with the same interface.
# ---------------------------------------------------------------------------
store = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)
print(f"\n4 · Stored {len(chunks)} chunks with their embeddings in the vector store")



# ===========================================================================
# PART 2 · QUERY
# ===========================================================================
SYSTEM = ("You are NBank's customer assistant. Answer ONLY from the policy text below. "
          "If the answer is not in the policy text, say you do not know. Be brief and quote amounts exactly.")


def rag_answer(question, vector_store, show_prompt=False):
    # 5. RETRIEVE: embed the question and find the 2 most similar chunks.
    hits = vector_store.similarity_search_with_score(question, k=2)
    print(f"\nPriya : {question}")
    print("   retrieved:")
    for doc, score in hits:
        print(f"      {score:.3f}  {doc.metadata['section']}")

    # 6. AUGMENT: put the retrieved chunks into the prompt.
    policy_text = "\n\n".join(f"[{d.metadata['section']}]\n{d.page_content}" for d, _ in hits)
    messages = [SystemMessage(content=f"{SYSTEM}\n\nPOLICY TEXT:\n{policy_text}"),
                HumanMessage(content=question)]
    if show_prompt:
        print("\n   ---- what the model actually receives ----")
        for m in messages:
            print("   " + f"{m.type.upper()}: {m.content}".replace("\n", "\n   "))
        print("   ------------------------------------------")

    # 7. GENERATE: the model answers from the policy text.
    reply = llm.invoke(messages)
    print(f"NBank : {reply.content}")
    print(f"        [{reply.usage_metadata['input_tokens']} tokens read]")


print("\n" + "=" * 70 + "\nPART 2 · Query: retrieve → augment → generate\n" + "=" * 70)
for i, q in enumerate(QUESTIONS):
    rag_answer(q, store, show_prompt=(i == 0))     # show the full prompt once

# ===========================================================================
# What breaks: remove one page from the book
# ===========================================================================
print("\n" + "=" * 70 + "\nWhat breaks · the index is missing section TL-04\n" + "=" * 70)
# Imagine last night's ingest job failed on one section. Rebuild the store without TL-04.
broken_store = InMemoryVectorStore.from_documents(
    [c for c in chunks if not c.metadata["section"].startswith("TL-04")], embedding=embeddings)
rag_answer(QUESTIONS[0], broken_store)

print("""
What to notice
  • With the right chunk in the prompt, the answers match the policy exactly (₹25,000, ₹500...).
  • "lost my debit card" found CD-01 even though the words differ: semantic search
    matches meaning, not keywords.
  • Each question reads only ~2 chunks, not the whole handbook: cheap and scalable.
  • With TL-04 missing, the right fact is gone. A good prompt makes the model say
    "I don't know"; a weak one lets it guess from a neighbouring section. No error is raised.
    So in production you monitor: index freshness, retrieval hits, grounded answers.
""")
