# langgraph-projects

A collection of projects, concepts, and production architectures exploring **LangGraph**. This repository serves as a progression from basic state machine orchestration to enterprise-grade, multi-agent LLM systems.

Unlike standard sequential LLM chains, these projects leverage LangGraph's cyclic graph architecture to build autonomous agents capable of reasoning, tool execution, state persistence, and multi-agent delegation.

## 📂 Repository Structure

The repository is divided into two primary categories: **Core Concepts** (explored via Jupyter Notebooks) and **Applied Architectures** (executable Python scripts).

### 1. Core Concepts (Jupyter Notebooks)

These notebooks isolate and demonstrate the fundamental mechanics of LangGraph's engine, state management, and routing.

* `basic_graph.ipynb`: Introduction to `StateGraph`, defining nodes, and rendering simple graph topologies.
* `sequential_graph.ipynb`: Constructing strict linear execution pipelines.
* `looping_graph.ipynb`: Implementing cycles and `while`-loop equivalents within a graph architecture.
* `conditional_graph.ipynb`: Dynamic routing using `add_conditional_edges` to evaluate state and alter execution pathways.
* `multiple_input_graph.ipynb`: Handling parallel execution branches and fan-in/fan-out data flows.
* `checkpointer_graph.ipynb`: Introduction to `MemorySaver` for thread-level state persistence and human-in-the-loop interruptions.
* `runnable_pipeline.ipynb`: Integrating standard LangChain Expression Language (LCEL) pipelines directly into graph nodes.

### 2. Applied Architectures (Python Scripts)

Production-ready implementations of various Agentic frameworks, utilizing tool calling, semantic routing, and vector retrieval.

* `agent_bot.py`: A foundational conversational agent demonstrating the base LLM-to-Graph integration.
* `memory_agent.py`: A stateful agent utilizing `MemorySaver` and the `add_messages` reducer to maintain conversation history across isolated user sessions.
* `ReAct_agent.py`: Implementation of the **Re-Act (Reason + Act)** loop. Features an LLM bound to custom Python tools (JSON Schema), a dedicated `ToolNode`, and a dynamic state machine that halts to execute local code before synthesizing a final response.
* `rag_agent.py`: An autonomous **Retrieval-Augmented Generation** workflow. The agent uses a Vector Store as a bound tool, allowing it to autonomously embed search queries, retrieve relevant document chunks, and generate grounded responses.
* `multi_agent.py`: An enterprise-grade **Supervisor Pattern** architecture. Utilizes `with_structured_output` to force a Supervisor LLM to act as a deterministic semantic router, delegating tasks to specialized worker agents (e.g., Coder, Researcher) based on user intent.

## Prerequisites & Setup

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/langgraph-projects.git
cd langgraph-projects

```


2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

```


3. **Install dependencies:**
*(Ensure you have LangChain, LangGraph, OpenAI, and Jupyter installed)*
```bash
pip install langchain langchain-openai langgraph jupyter python-dotenv

```


4. **Environment Variables:**
Create a `.env` file in the root directory and add your API keys. (Note: `.env` is ignored by Git to protect secrets).
```env
OPENAI_API_KEY=sk-your-api-key-here

```



## Running the Projects

**To run the interactive scripts:**
Execute the Python files directly from your terminal. They are configured with a `while True` loop to act as a local CLI server.

```bash
python ReAct_agent.py

```

Type `exit` to cleanly shut down the state machine loop.

**To explore the notebooks:**
Boot up your Jupyter environment to run the isolated concept cells.

```bash
jupyter notebook

```

## Key Technical Concepts Demonstrated

* **State Reducers (`add_messages`):** Handling state mutations via deterministic UUID upserts rather than blind list concatenation to prevent infinite loops.
* **Dynamic System Prompts:** Injecting system instructions at the node level to separate static configuration from persistent user memory.
* **The Execution Delta:** Enforcing functional purity by ensuring nodes never mutate global state directly, but instead return Deltas for the LangGraph engine to merge.
* **Structured Output Routing:** Bypassing native text generation to force strict JSON schema outputs for deterministic multi-agent handoffs.