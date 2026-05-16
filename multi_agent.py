import os
from typing import Annotated, Sequence, TypedDict, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ==========================================
# 1. THE STATE BLUEPRINT
# ==========================================
class MultiAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # This is our custom routing flag. It will overwrite on every turn.
    next_node: str 

# ==========================================
# 2. THE SUPERVISOR (The Routing Brain)
# ==========================================
# We define a strict Pydantic schema. 
# We are forcing OpenAI to reply with ONLY this JSON structure.
class RouterDecision(BaseModel):
    next_node: Literal["Researcher", "Coder", "FINISH"] = Field(
        description="The exact name of the next agent to route to, or FINISH if the user's request is completely fulfilled."
    )

llm = ChatOpenAI(model="gpt-4o", temperature=0)
# We bind the schema to the LLM. It can no longer return normal text.
supervisor_llm = llm.with_structured_output(RouterDecision)

def supervisor_node(state: MultiAgentState):
    """Evaluates the conversation and decides who speaks next."""
    print("-> [SUPERVISOR] Evaluating state...")
    
    sys_msg = SystemMessage(
        content="You are a supervisor managing a conversation between a User, a Researcher, and a Coder. "
                "Read the history. If the user asks a factual question, route to 'Researcher'. "
                "If the user asks for code or scripts, route to 'Coder'. "
                "If the user is just saying hello or the task is done, route to 'FINISH'."
    )
    
    # Send the history to the LLM
    decision = supervisor_llm.invoke([sys_msg] + list(state["messages"]))
    
    # Return the Delta. We are strictly updating the routing flag.
    # Notice we do NOT update the 'messages' array here, so the Supervisor remains "invisible" to the user.
    return {"next_node": decision.next_node}

# ==========================================
# 3. THE WORKER AGENTS
# ==========================================
def researcher_node(state: MultiAgentState):
    """The Research Specialist."""
    print("-> [RESEARCHER] Executing...")
    sys_msg = SystemMessage(content="You are a senior researcher. Provide highly detailed, factual answers.")
    response = llm.invoke([sys_msg] + list(state["messages"]))
    return {"messages": [response]}

def coder_node(state: MultiAgentState):
    """The Code Specialist."""
    print("-> [CODER] Executing...")
    sys_msg = SystemMessage(content="You are a senior software engineer. Provide exact, production-ready code.")
    response = llm.invoke([sys_msg] + list(state["messages"]))
    return {"messages": [response]}

# ==========================================
# 4. THE CUSTOM ROUTER FUNCTION
# ==========================================
def custom_router(state: MultiAgentState):
    """The Engine executes this. It strictly reads the overwritten routing flag."""
    destination = state["next_node"]
    
    if destination == "FINISH":
        return END
    
    # Otherwise, return the exact string matching the node name
    return destination

# ==========================================
# 5. GRAPH TOPOLOGY
# ==========================================
graph = StateGraph(MultiAgentState)

# Add all 3 AI entities
graph.add_node("Supervisor", supervisor_node)
graph.add_node("Researcher", researcher_node)
graph.add_node("Coder", coder_node)

# Step 1: The user's input always goes to the Supervisor first
graph.add_edge(START, "Supervisor")

# Step 2: The Supervisor hits our custom router to turn the execution path
graph.add_conditional_edges("Supervisor", custom_router)

# Step 3: When a worker finishes, unconditionally force control BACK to the Supervisor
graph.add_edge("Researcher", "Supervisor")
graph.add_edge("Coder", "Supervisor")

memory = MemorySaver()
agent = graph.compile(checkpointer=memory)

if __name__ == "__main__":
    print("\n--- Multi-Agent Network Online ---")
    config = {"configurable": {"thread_id": "multi_agent_001"}}

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == "exit":
            break
            
        final_state = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]}, 
            config=config
        )
        
        print(f"\nAI: {final_state['messages'][-1].content}")