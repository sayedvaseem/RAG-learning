from langchain_chroma import Chroma
from langchain_cohere import CohereEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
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
relevant_docs = retriever.invoke(query)

# print(f"User query: {query}")
# print("---context---")
# for i,doc in enumerate(relavant_docs,1):
#     print(f"document {i}\n {doc.page_content}\n")

combined_input = f"""Based on the following documents, please answer this question: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""

model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input),
]

result = model.invoke(messages)

print("\n--- Generated Response ---")

print("Content only:")
print(result.text)