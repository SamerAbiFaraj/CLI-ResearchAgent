"""
agent.py — ReAct agent setup & structured-output variant.

LLM classes used:
  OllamaLLM   — text completion, used for the ReAct loop
  ChatOllama  — chat/instruction model, required for structured output
  ChatOpenAI  — OpenAI chat model (opt-in via USE_OPENAI=1)
"""

import os
import json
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
# LLM factories
# ─────────────────────────────────────────────────────────────────────────────

def _build_llm(temperature: float = 0):
    """
    OllamaLLM (text completion) — used for the ReAct loop.
    Not suitable for structured output; use _build_chat_llm() for that.

    .env options
    ------------
    OLLAMA_MODEL=llama3          local model (default: mistral:7b)
    OLLAMA_BASE_URL=...          Ollama address (default: localhost:11434)
    USE_OPENAI=1                 opt-in to OpenAI
    OPENAI_API_KEY=sk-...        required when USE_OPENAI=1
    OPENAI_MODEL=gpt-4o-mini     optional, default gpt-4o-mini
    """
    use_openai = os.getenv("USE_OPENAI", "0").strip() == "1"

    if use_openai:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        print(f"[agent] Using OpenAI model: {model}")
        return ChatOpenAI(model=model, temperature=temperature)

    try:
        from langchain_ollama import OllamaLLM
    except ImportError:
        raise ImportError("Run:  pip install langchain-ollama")

    model = os.getenv("OLLAMA_MODEL", "mistral:7b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    print(f"[agent] Using LOCAL Ollama model: {model}  ({base_url})")
    return OllamaLLM(model=model, base_url=base_url, temperature=temperature)


def _build_chat_llm(temperature: float = 0):
    """
    ChatOllama (chat/instruct model) — required for structured output.
    with_structured_output() only works on chat models, not text completers.
    """
    use_openai = os.getenv("USE_OPENAI", "0").strip() == "1"

    if use_openai:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        print(f"[agent] Using OpenAI model: {model}")
        return ChatOpenAI(model=model, temperature=temperature)

    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        raise ImportError("Run:  pip install langchain-ollama")

    model = os.getenv("OLLAMA_MODEL", "mistral:7b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    print(f"[agent] Using LOCAL ChatOllama model: {model}  ({base_url})")
    return ChatOllama(model=model, base_url=base_url, temperature=temperature)


# ─────────────────────────────────────────────────────────────────────────────
# Project 1.1 + 1.3 — ReAct agent
# ─────────────────────────────────────────────────────────────────────────────

def build_react_agent(
    temperature: float = 0,
    verbose: bool = True,
    max_iterations: int = 8,
) -> AgentExecutor:
    """Build and return an AgentExecutor running the ReAct loop."""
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
    """
    Returns a chain that produces a typed ResearchReport object.

    Routing logic:
      - OpenAI (USE_OPENAI=1) uses with_structured_output() natively.
      - Ollama skips it entirely — llama3/mistral do not support the
        Ollama tools API that with_structured_output() requires.
        Instead we use prompt-based JSON parsing via _ManualStructuredChain.
    """
    use_openai = os.getenv("USE_OPENAI", "0").strip() == "1"
    llm = _build_chat_llm(temperature=0)

    if use_openai:
        return llm.with_structured_output(ResearchReport)

    # Ollama path — bypass with_structured_output entirely
    return _ManualStructuredChain(llm)


class _ManualStructuredChain:
    """
    Fallback structured output for models that don't support JSON mode.
    Prompts the LLM to return a specific JSON shape, then parses it.
    This teaches an important lesson: structured output = prompt engineering
    when the model doesn't have native support.
    """

    SCHEMA_PROMPT = """\
You are a research analyst. Respond ONLY with a valid JSON object — no markdown, 
no explanation, no code fences. Use exactly this structure:

{{
  "title": "concise report title",
  "summary": "2-3 sentence executive summary",
  "key_findings": ["finding 1", "finding 2", "finding 3"],
  "sources": ["source or URL 1", "source or URL 2"]
}}

Topic: {topic}
JSON:"""

    def __init__(self, llm):
        self.llm = llm

    def invoke(self, topic: str) -> ResearchReport:
        prompt = self.SCHEMA_PROMPT.format(topic=topic)
        response = self.llm.invoke(prompt)

        # ChatOllama returns an AIMessage object; extract the text content
        raw = response.content if hasattr(response, "content") else str(response)

        # Strip markdown code fences if the model added them anyway
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        try:
            data = json.loads(raw)
            return ResearchReport(**data)
        except Exception as e:
            # Return a best-effort report rather than crashing
            return ResearchReport(
                title="Parse Error",
                summary=f"Could not parse model output as JSON: {e}",
                key_findings=[raw[:500]],
                sources=[],
            )