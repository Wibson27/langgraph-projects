from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

class ChatState(TypedDict):
    messages: List[HumanMessage]

llm = ChatOpenAI(model = "gpt-4o")

def process(state: ChatState) -> ChatState:
    response = llm.invoke(state["messages"])
    print(f"LLM Response: {response.content}")
    return state

graph = StateGraph(ChatState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()
user_input = ""
while user_input.lower() != "exit":
    user_input = input("Enter your message: ")
    agent.invoke({"messages": [HumanMessage(content=user_input)]})