"""
agent.py — ReAct agent setup & structured-output variant.
"""

import os
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

try:
    from langchain.agents import create_react_agent, AgentExecutor
except ImportError:
    from langchain_community.agent_toolkits import create_react_agent  # type: ignore
    from langchain.agents import AgentExecutor

from agent.prompts import REACT_TEMPLATE
from agent.tools import get_all_tools


# ─────────────────────────────────────────────────────────────────────────────
# 1.4 — Pydantic schema for structured output
# ─────────────────────────────────────────────────────────────────────────────

class ResearchReport(BaseModel):
    """Structured research report returned by the structured-output agent."""
    title: str = Field(description="Concise title for the report")
    summary: str = Field(description="2-3 sentence executive summary")
    key_findings: list[str] = Field(description="3-5 key findings as bullet points")
    sources: list[str] = Field(description="URLs or references consulted")


# ─────────────────────────────────────────────────────────────────────────────
# LLM factory — Ollama is default, OpenAI is opt-in via USE_OPENAI=1
# ─────────────────────────────────────────────────────────────────────────────

def _build_llm(temperature: float = 0):
    """
    Return an OllamaLLM or ChatOpenAI instance.

    .env options
    ------------
    OLLAMA_MODEL=mistral:7b     which local model to load (default: mistral:7b)
    OLLAMA_BASE_URL=...         Ollama server address (default: localhost:11434)
    USE_OPENAI=1                opt-in to OpenAI instead of Ollama
    OPENAI_API_KEY=sk-...       only needed when USE_OPENAI=1
    OPENAI_MODEL=gpt-4o-mini    only needed when USE_OPENAI=1
    """
    use_openai = os.getenv("USE_OPENAI", "0").strip() == "1"

    if use_openai:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        print(f"[agent] Using OpenAI model: {model}")
        return ChatOpenAI(model=model, temperature=temperature)

    # Default — local Ollama (uses langchain-ollama, not deprecated langchain-community)
    try:
        from langchain_ollama import OllamaLLM
    except ImportError:
        raise ImportError(
            "langchain-ollama is required.\n"
            "Run:  pip install langchain-ollama"
        )
    model = os.getenv("OLLAMA_MODEL", "mistral:7b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    print(f"[agent] Using LOCAL Ollama model: {model}  ({base_url})")
    return OllamaLLM(model=model, base_url=base_url, temperature=temperature)


# ─────────────────────────────────────────────────────────────────────────────
# Project 1.1 + 1.3 — ReAct agent with multi-tool support
# ─────────────────────────────────────────────────────────────────────────────

def build_react_agent(
    temperature: float = 0,
    verbose: bool = True,
    max_iterations: int = 8,
) -> AgentExecutor:
    llm = _build_llm(temperature)
    tools = get_all_tools()
    prompt = PromptTemplate.from_template(REACT_TEMPLATE)
    react_agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    return AgentExecutor(
        agent=react_agent,
        tools=tools,
        verbose=verbose,
        max_iterations=max_iterations,
        handle_parsing_errors=(
            "Check your output format. You must use:\n"
            "Thought: ...\nAction: <tool_name>\nAction Input: <input>\n"
            "or end with:\nFinal Answer: <answer>"
        ),
        return_intermediate_steps=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Project 1.4 — Structured output agent
# ─────────────────────────────────────────────────────────────────────────────

def build_structured_agent():
    """LLM chain that always returns a typed ResearchReport object."""
    llm = _build_llm(temperature=0)
    return llm.with_structured_output(ResearchReport)


if __name__ == "__main__":
    executor = build_react_agent(verbose=True)
    result = executor.invoke({"input": "What is today's date and what is 20% ROI on $5000?"})
    print("\n=== FINAL ANSWER ===")
    print(result["output"])