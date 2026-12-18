
import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_cohere import CohereEmbeddings

# Load environment variables
load_dotenv()

# Verify API key
if not os.getenv("COHERE_API_KEY"):
    raise ValueError("COHERE_API_KEY not found!")

print("Cohere API key loaded successfully!")

persistent_directory = "db/chroma_db"

embedding_model = CohereEmbeddings(
    model="embed-v5.0-pro"
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

query = "What was NVIDIA's first graphics accelerator called?"

print(f"Query: {query}\n")

# Method 1: Similarity search
print("------ Method 1: Similarity Search ------")

retriever = db.as_retriever(search_kwargs={"k": 3})

docs = retriever.invoke(query)

print(f"Retrieved {len(docs)} documents\n")

for i, doc in enumerate(docs, 1):
    print(f"Document {i}\n")
    print(f"{doc.page_content}\n")


#

# METHOD 2: Similarity with Score Threshold
# Only returns documents above a certain similarity score

# print("\n === METHOD 2: Similarity with Score Threshold")
# retriever = db. as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 3,
#         "score_threshold": 0.3 # Only return docs with similarity >= 0.3
#     }
# )

# docs = retriever. invoke(query)
# print(f"Retrieved {len(docs)} documents (threshold: 0.3) :\n")

# for i, doc in enumerate(docs, 1):
#     print(f"Document {i}:")
#     print(f"{doc.page_content}\n")


# METHOD 3: Maximum Marginal Relevance (MMR)
# Balances relevance and diversity - avoids redundant results


# print("\n === METHOD 3: Maximum Marginal Relevance (MMR) === ")
# retriever = db.as_retriever(
#     search_type="mmr",
#     search_kwargs={
#         "k": 3,
#         "fetch_k": Iø,
#         "lambda_mult": 0.5
#     }
# )


# docs = retriever. invoke(query)
# print(f"Retrieved {len(docs)} documents (2=0.5):\n")

# for i, doc in enumerate(docs, 1):
#     print(f"Document {i}:")
#     print(f"{doc.page_content}\n")