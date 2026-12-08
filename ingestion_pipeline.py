import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path="docs"):
    print(f"Loading documents from {docs_path}")

    #checking if docs directory exist
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"the directory {docs_path} does not exist . please create it")

    #Load all .txt file form docs directory

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"no .txt files found in {docs_path} . please add your documents")
    
    for i ,doc in enumerate(documents[:2]):
        print(f"\nDocuments{i+1}:")
        print(f" Source : {doc.metadata['source']}")
        print(f" content length: {len(doc.page_content)} characters")
        print(f"content preview: {doc.page_content[:100]}")
    return documents

def main():
    print("Main function")
    documents = load_documents(docs_path="docs")

if __name__ == "__main__":
    main()