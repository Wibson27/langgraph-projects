import os
from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def get_weather(location: str) -> str:
    """Fetches the current weather for a specific location. Use this whenever the user asks about weather."""
    # Dummy weather data.
    if "tokyo" in location.lower():
        return "72 degrees and sunny"
    elif "london" in location.lower():
        return "50 degrees and raining"
    return f"I don't have weather data for {location}."

@tool
def get_stock_price(ticker: str) -> str:
    """Fetches the current stock price for a given ticker symbol."""
    if ticker.upper() == "AAPL":
        return "$185.20"
    return "Stock data unavailable."

tools = [get_weather, get_stock_price]

llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools(tools)

def chatbot_node(state: AgentState):
    """Injects the system prompt dynamically."""
    
    sys_msg = SystemMessage(
        content="You are a helpful AI assistant with access to real-time tools. "
                "Always use your tools if you need to answer a factual question."
    )
    
    api_payload = [sys_msg] + list(state["messages"])
    
    response = llm_with_tools.invoke(api_payload)
    
    return {"messages": [response]}

graph = StateGraph(AgentState)

graph.add_node("chatbot", chatbot_node)
graph.add_node("tools", ToolNode(tools)) # The pre-built execution node

graph.add_edge(START, "chatbot")

# The Router looks at state["messages"][-1]
# If it sees a tool_call, it routes to "tools". Otherwise, it routes to END.
graph.add_conditional_edges("chatbot", tools_condition)

# When the tool is done executing, force it back to the chatbot so it can read the result
graph.add_edge("tools", "chatbot")

memory = MemorySaver()

agent = graph.compile(checkpointer=memory)

if __name__ == "__main__":
    print("Type 'exit' to quit.")
    
    config = {"configurable": {"thread_id": "user_session_001"}}

    while True:
        user_input = input("\nYou: ")
        
        if user_input.lower() == "exit":
            print("Shutting down server...")
            break
            
        final_state = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]}, 
            config=config
        )
        
        # The Engine returns the final Global State. We grab the very last message (messages[-1]) to print to the terminal.
        final_ai_message = final_state["messages"][-1].content
        print(f"AI: {final_ai_message}")