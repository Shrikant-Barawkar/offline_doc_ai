from pathlib import Path
import requests
import json

from sentence_transformers import SentenceTransformer
import numpy as np


# 1. Load text file (same as before)
def load_text_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


# 2. Simple text splitting (same)
def simple_split(text: str, max_chars: int = 200):
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) + 1 <= max_chars:
            current = (current + " " + s).strip()
        else:
            if current:
                chunks.append(current)
            current = s
    if current:
        chunks.append(current)
    return chunks


# 3. Simple vector store (same)
class SimpleVectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.texts = []
        self.embeddings = None

    def add_texts(self, texts):
        self.texts = list(texts)
        self.embeddings = self.model.encode(self.texts, convert_to_numpy=True, normalize_embeddings=True)

    def search(self, query: str, k: int = 3):
        if self.embeddings is None or len(self.texts) == 0:
            return []
        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        scores = np.dot(self.embeddings, q_emb)
        top_idx = np.argsort(scores)[::-1][:k]
        return [(self.texts[i], float(scores[i])) for i in top_idx]


# 4. NEW: Ask Ollama for a natural answer
def ask_ollama(prompt: str, model: str = "llama3.2:3b") -> str:
    url = "http://localhost:11434/api/generate"
    data = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1}
    }
    try:
        response = requests.post(url, json=data)
        return response.json()["response"]
    except:
        return "Error: Ollama not running or model not found. Run 'ollama run llama3.2:3b' first."


def main():
    # Load and process document
    text = load_text_file("D:\\Shrikant RnD projects\\AI for file reading\\offline_doc_ai\\data\\note.txt")
    print("✅ Loaded document")

    chunks = simple_split(text)
    print(f"✅ Split into {len(chunks)} chunks")

    # Build search index
    store = SimpleVectorStore()
    store.add_texts(chunks)
    print("✅ Vector store ready")

    print("\n🤖 Offline AI ready! Ask questions about your document.\n")

    while True:
        query = input("Q: ").strip()
        if query.lower() in {"exit", "quit", "bye"}:
            break

        # Find relevant chunks
        results = store.search(query, k=3)
        context = "\n\n".join([txt for txt, _ in results])

        # Build prompt for LLM
        prompt = f"""Answer the question based ONLY on the following context from my document.
If the answer isn't in the context, say "I don't know".

Context:
{context}

Question: {query}

Answer:"""

        # Get AI answer
        answer = ask_ollama(prompt)
        print(f"\n🤖 AI: {answer}\n")


if __name__ == "__main__":
    main()
