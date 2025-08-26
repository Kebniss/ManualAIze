import os
import glob
import time
import functools
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Qdrant
from langchain_openai import OpenAIEmbeddings
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langgraph.graph import StateGraph, END
from .state import AgentState
from .nodes import (
    retrieve_node,
    writer_node,
    router_node,
    create_search_agent_node,
)

def load_documents_and_create_retriever(data_dir="./data", db_path="./qdrant_db"):
    print(f"Starting document loading process...")
    print(f"Data directory: {data_dir}")
    print(f"Database path: {db_path}")
    
    # Initialize embeddings
    print("Initializing OpenAI embeddings...")
    try:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        print("OpenAI embeddings initialized successfully")
    except Exception as e:
        print(f"Error initializing OpenAI embeddings: {e}")
        raise e

    # Check if the database directory exists
    if os.path.exists(db_path):
        # Load the existing Qdrant database
        print(f"Loading existing vector store from {db_path}")
        vectorstore = Qdrant.from_existing_collection(
            path=db_path,
            collection_name="Manuals",
            embedding=embeddings,
        )
    else:
        # Create and persist the database if it doesn't exist
        print(f"Creating new vector store at {db_path}")
        pdf_files = glob.glob(f"{data_dir}/*.pdf")
        print(f"Found {len(pdf_files)} PDF files: {pdf_files}")
        
        all_documents = []
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        
        for pdf_file in pdf_files:
            try:
                print(f"Loading PDF: {pdf_file}")
                loader = PyPDFLoader(pdf_file)
                pages = loader.load()
                print(f"Loaded {len(pages)} pages from {pdf_file}")
                documents = text_splitter.split_documents(pages)
                print(f"Split into {len(documents)} chunks")
                all_documents.extend(documents)
            except Exception as e:
                print(f"Error loading {pdf_file}: {e}")

        print(f"Total documents to process: {len(all_documents)}")
        
        if len(all_documents) == 0:
            print("No documents loaded! Cannot create vector store.")
            raise ValueError("No documents were loaded from PDFs")

        # Test embedding creation
        print("Testing embedding creation...")
        try:
            test_text = all_documents[0].page_content[:100]  # First 100 chars
            print(f"Testing with text: {test_text}")
            test_embedding = embeddings.embed_query(test_text)
            print(f"Test embedding successful, length: {len(test_embedding)}")
        except Exception as e:
            print(f"Test embedding failed: {e}")
            raise e

        # Create the Qdrant database from documents
        print("Creating Qdrant vector store...")
        try:
            vectorstore = Qdrant.from_documents(
                all_documents,
                embeddings,
                path=db_path,
                collection_name="Manuals"
            )
            print("Qdrant vector store created successfully")
        except Exception as e:
            print(f"Error creating Qdrant vector store: {e}")
            raise e
    
    # Create the retriever
    print("Creating retriever...")
    naive_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    compressor = CohereRerank(model="rerank-v3.5")
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=naive_retriever
    )
    
    print("Retriever created successfully")
    return compression_retriever

def create_graph():
    retriever = load_documents_and_create_retriever()
    search_node = create_search_agent_node()
    
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("Retrieve", functools.partial(retrieve_node, retriever=retriever))
    graph.add_node("Writer", writer_node)
    graph.add_node("Search", search_node)
    graph.add_node("Router", functools.partial(router_node, members=["Search", "Writer"]))
    
    # Set entry point
    graph.set_entry_point("Retrieve")
    
    # Add edges
    graph.add_edge("Retrieve", "Router")
    graph.add_conditional_edges(
        "Router",
        lambda x: x["next"],
        {
            "Search": "Search",
            "Writer": "Writer",
        },
    )
    graph.add_edge("Search", "Writer")
    graph.add_edge("Writer", END)
    
    # Compile the graph
    return graph.compile()
