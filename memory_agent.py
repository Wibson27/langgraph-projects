import os
import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AnyMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver # 1. Import Checkpointer
from dotenv import load_dotenv

load_dotenv()

class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    
llm = ChatOpenAI(model="gpt-4o")

def process(state: ChatState) -> dict:
    response = llm.invoke(state["messages"])
    print(f"LLM Response: {response.content}")
    return {"messages": [response]}

graph = StateGraph(ChatState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

memory = MemorySaver()

agent = graph.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "session_001"}}

while True:
    user_input = input("\nYou: ")
    
    if user_input.lower() == "exit":
        print("Ending chat...")
        break
        
    agent.invoke(
        {"messages": [HumanMessage(content=user_input)]}, 
        config=config
    )