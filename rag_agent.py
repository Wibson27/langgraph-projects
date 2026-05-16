import os
from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv

# LangChain Vector & Retrieval Imports
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.tools.retriever import create_retriever_tool

# LangGraph / Agent Imports
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# In a real app, this would be a PyPDFLoader to read from a file.
veriflair_docs = """
# VeriFlair Reputation Protocol v2.0 - Technical Documentation

## 1. System Overview
VeriFlair is an AI-driven reputation system designed for blockchain ecosystems. It evaluates user trust scores dynamically by parsing on-chain transaction history and off-chain social proofs.

## 2. The Scoring Algorithm (TrustScore)
The TrustScore is a normalized float between 0.00 and 1.00. 
- A score below 0.35 triggers an automatic wallet quarantine.
- A score above 0.85 grants 'Validator' status, reducing gas fees by 15%.
The calculation formula weights on-chain volume at 60% and off-chain social verification at 40%.

## 3. API Endpoints
- POST `/api/v2/evaluate` : Submits a wallet address for scoring. Requires a Bearer token.
- GET `/api/v2/status/{wallet_id}` : Retrieves the current TrustScore and quarantine status.
"""

print("Initializing Vector Database...")

# A. Convert the raw text into a LangChain Document object
document = Document(page_content=veriflair_docs, metadata={"source": "veriflair_spec.md"})

# B. Chunk the document. 
# chunk_size=200 ensures it gets split into multiple pieces so we can test the search algorithm.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunked_docs = text_splitter.split_documents([document])

# C. Embed the chunks and load them into RAM as searchable mathematical vectors.
vector_store = InMemoryVectorStore.from_documents(chunked_docs, OpenAIEmbeddings())

# D. Create the Retriever (The search engine interface)
# k=2 means "return the top 2 most mathematically relevant chunks"
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# E. Wrap the Retriever in a Tool Schema for the LLM
retriever_tool = create_retriever_tool(
    retriever,
    name="search_veriflair_docs",
    description="Searches the VeriFlair technical documentation. Use this to find information about scoring algorithms, APIs, and system architecture."
)

tools = [retriever_tool]

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm_with_tools = llm.bind_tools(tools)

def chatbot_node(state: AgentState):
    """The brain of the agent. Instructed to use the RAG tool."""
    
    sys_msg = SystemMessage(
        content="You are an expert technical support engineer for the VeriFlair protocol. "
                "You must strictly use the `search_veriflair_docs` tool to answer user questions. "
                "Never guess or hallucinate API endpoints or algorithms."
    )
    
    api_payload = [sys_msg] + list(state["messages"])
    response = llm_with_tools.invoke(api_payload)
    
    return {"messages": [response]}

graph = StateGraph(AgentState)
graph.add_node("chatbot", chatbot_node)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", tools_condition)
graph.add_edge("tools", "chatbot")

memory = MemorySaver()
agent = graph.compile(checkpointer=memory)

if __name__ == "__main__":
    print("\n--- RAG Agent Online. Type 'exit' to quit. ---")
    config = {"configurable": {"thread_id": "session_002"}}

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == "exit":
            break
            
        final_state = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]}, 
            config=config
        )
        
        final_ai_message = final_state["messages"][-1].content
        print(f"AI: {final_ai_message}")