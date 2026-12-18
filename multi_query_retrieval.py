from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_cohere import CohereEmbeddings
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List

load_dotenv()

persistent_directory = "db/chroma_db"
embedding_model = CohereEmbeddings(model="embed-v5.0-pro")
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function = embedding_model,
    collection_metadata={"hnsw:space":"cosine"}


)

class QueryVariations(BaseModel):
    queries : List[str]

original_query = "How does Nvidia make money"
print(f"original query : {original_query}\n")

llm_with_tools = llm.with_structured_output(QueryVariations)

prompt = f"""Generate 3 different variations of this query that would help retrieve relevant documents:
Original query: {original_query}
Return 3 alternative queries that rephrase or approach the same question from different angles."""

response = llm_with_tools.invoke(prompt)
query_variations = response.queries

print("Generated query variations")
for i , variations in enumerate(query_variations,1):
    print(f"{i},{variations}")
print("\n"+"="*50)


retriever = db.as_retriever(search_kwargs ={"k" : 5})
all_retrieval_results = []

for i,query in enumerate(query_variations,1):
    print(f"\n === RESULTS FOR QUERY {i}: {query} === ")

    docs = retriever. invoke(query)
    all_retrieval_results.append(docs) 

    print(f"Retrieved {len(docs)} documents:\n")

    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content [: 150]} ... \n")

    print("-" * 50)

print("\n" + "="*60)
print("Multi-Query Retrieval Complete!")

