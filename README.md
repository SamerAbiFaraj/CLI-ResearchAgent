# Week 1 Capstone — CLI Research Agent (ReAct)

> **Projects 1.1 · 1.2 · 1.3 · 1.4 unified into one runnable capstone.**

---

## What this teaches you

| Concept | Where it lives |
|---|---|
| **ReAct loop** (Reason → Act → Observe) | `agent/agent.py` → `AgentExecutor` |
| **Tool use** (web search, Wikipedia, finance) | `agent/tools.py` |
| **Prompt as architecture** | `agent/prompts.py` |
| **Structured output** (Pydantic schema) | `agent/agent.py` → `build_structured_agent()` |
| **Local LLM** (Ollama swap, Project 1.2) | `agent/agent.py` → `_build_llm()` |

---

## Repo structure

```
week1-research-agent/
├── agent/
│   ├── __init__.py        # public API
│   ├── tools.py           # web_search, wikipedia, calculate_roi, …
│   ├── agent.py           # build_react_agent() + build_structured_agent()
│   └── prompts.py         # REACT_TEMPLATE + STRUCTURED_PROMPT
├── main.py                # CLI entry point (REPL + one-shot + structured mode)
├── requirements.txt
├── .env.example           # copy to .env and fill in OPENAI_API_KEY
└── README.md
```

---

## Quick start

```bash
# 1. Clone / unzip the project
cd week1-research-agent

# 2. Create a virtual environment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your API key
cp .env.example .env
# edit .env → paste your OPENAI_API_KEY

# 5. Run the interactive REPL
python main.py
```

---

## Usage

### Interactive REPL (default)
```
python main.py

You › What are the top 3 NFT projects right now?
You › :tools                          # list available tools
You › :structured LangGraph features  # structured report, no tool loop
You › :quit
```

### One-shot query
```bash
python main.py --query "What are the top 3 NFT projects in 2026?"
```

### Structured report (Project 1.4)
```bash
python main.py --mode structured --query "Summarise the latest LangGraph features"
# Returns a typed ResearchReport JSON object
```

### Verbose mode (see the full Thought/Action/Observation trace)
```bash
python main.py --verbose --query "Calculate ROI on $10,000 growing to $14,500"
```

---

## Run locally with Ollama (free, no API key)

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
ollama serve          # runs at localhost:11434

# Tell the agent to use it
USE_OLLAMA=1 python main.py
```

---

## Available tools

| Tool | Description |
|---|---|
| `web_search` | DuckDuckGo — current events, news, prices |
| `wikipedia` | Background knowledge, concepts, history |
| `calculate_roi` | ROI % given investment + returns |
| `compound_growth` | Compound interest over N years |
| `get_current_date` | Today's UTC date/time |
| `summarise_json` | Pretty-print raw JSON strings |

Adding a new tool takes ~5 lines:
```python
# agent/tools.py
from langchain.tools import tool

@tool
def my_tool(input: str) -> str:
    """One-line description the agent uses to decide when to call this."""
    return "result"
```
Then add it to `get_all_tools()`.

---

## The ReAct loop visualised

```
User question
     │
     ▼
  Thought ──► Action ──► Tool call
     ▲                       │
     │       Observation ◄───┘
     │           │
     └───────────┘   (repeat until…)
                 │
                 ▼
           Final Answer
```

---

## Week 1 → Week 4 progression

| Week | What you'll add |
|---|---|
| **1 (now)** | Single ReAct agent, multi-tool, structured output |
| **2** | Memory: conversation history, vector store recall |
| **3** | Planning: task decomposition, sub-goal chains |
| **4** | Evaluation: scoring agent runs, prompt iteration |

---

*Built as part of a 4-week Agentic AI learning sprint.*