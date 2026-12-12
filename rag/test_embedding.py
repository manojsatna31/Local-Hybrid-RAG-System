from langchain_ollama import OllamaEmbeddings

emb = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)

result = emb.embed_query(
    "What is Java?"
)

print(len(result))