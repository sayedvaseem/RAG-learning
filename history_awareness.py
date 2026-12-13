from langchain_cohere import CohereEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from dotenv import load_dotenv

load_dotenv()


persistent_directory = "db/chroma_db"
embeddings = CohereEmbeddings(model="embed-v5.0-pro")
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function= embeddings,
    collection_metadata={"hnsw:space" : "cosine"}
)

model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

chat_History = []
def ask_question(user_question):
    print(f"\n ---- you asked : {user_question} ----")
    if chat_History:

        messages = [
            SystemMessage(content="Given the chat history , rewrite the new question to be standalone and searchable. Just return the rewritten question."),
        ] + chat_History + [
            HumanMessage(content=f"new question :{user_question}")
        ]

        result = model.invoke(messages)
        search_question = result.text.strip()
        print(f"searching for : {search_question}")
    else :
        search_question = user_question


    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)

    print(f"Found : {len(docs)} revelant documents")
    for i,doc in enumerate(docs,1):
        lines = doc.page_content.split('\n')[:2]
        preview = '\n'.join(lines)
        print(f"  Doc {i}: {preview}...")

    combined_input = f"""Based on the following documents, please answer this question: {search_question}
    Document :
    {"\n".join([f"- {doc.page_content}" for doc in docs])}

    Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
    """

    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
    ] + chat_History + [
        HumanMessage(content=combined_input)
    ]

    result = model.invoke(messages)
    answer = result.text
    chat_History.append(HumanMessage(content=user_question))
    chat_History.append(AIMessage(content=answer))
    print(f"answer : {answer}")
    return answer
def start_chat():
    print("Ask me questions! Type 'quit' to exit.")
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() == 'quit':
            print("Goodbye!")
            break
            
        ask_question(question)
start_chat()



