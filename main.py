from flask import Flask, request, render_template
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

app = Flask(__name__)

# Load AI model
qa_model = pipeline("text2text-generation", model="google/flan-t5-small")

# Load embeddings
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Setup vector database
chroma_client = chromadb.Client(Settings(persist_directory="./data"))
collection = chroma_client.get_or_create_collection("notes")

# Load notes
with open("notes.txt", "r", encoding="utf-8") as f:
    notes = f.readlines()
embeddings = embedder.encode(notes).tolist()
collection.add(documents=notes, embeddings=embeddings, ids=[str(i) for i in range(len(notes))])

def ask_bot(question):
    result = collection.query(
        query_embeddings=embedder.encode([question]).tolist(),
        n_results=2
    )
    context = " ".join(result["documents"][0])
    prompt = f"Use this info to answer:\n{context}\nQuestion: {question}\nAnswer:"
    answer = qa_model(prompt, max_length=80)[0]["generated_text"]
    return answer[len(prompt):].strip()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    question = request.form["question"]
    answer = ask_bot(question)
    return {"answer": answer}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000)