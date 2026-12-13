from langchain_chroma import Chroma
from langchain_cohere import CohereEmbeddings

from dotenv import load_dotenv

load_dotenv()

persistent_directory = "db/chroma_db"
embedding_model = CohereEmbeddings(
    model="embed-v5.0-pro"
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function= embedding_model,
    collection_metadata={"hnsw:space" : "cosine"}
)

query = "What was NVIDIA's first graphics accelerator called?"
retriever = db.as_retriever(search_kwargs ={"k":5})
relavant_docs = retriever.invoke(query)

print(f"User query: {query}")
print("---context---")
for i,doc in enumerate(relavant_docs,1):
    print(f"document {i}\n {doc.page_content}\n")
