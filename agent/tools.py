"""
tools.py — Every tool the agent can use.

Tools are the agent's superpower: they let the LLM reach beyond its
training data and interact with the real world.

Adding a new tool is as simple as writing a Python function and
decorating it with @tool.
"""

import json
import datetime
from langchain.tools import tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper


# ── Web search (uses ddgs directly — bypasses the broken LangChain wrapper) ───
@tool
def web_search(query: str) -> str:
    """
    Search the web for current information using DuckDuckGo.
    Use this for recent events, news, prices, or anything that may have
    changed after the model's training cutoff.
    Input: a plain-English search query.
    """
    try:
        from ddgs import DDGS
    except ImportError:
        raise ImportError("Run:  pip install ddgs")

    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=5))

    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r.get('title', '')}\n   {r.get('body', '')}\n   {r.get('href', '')}")
    return "\n\n".join(lines)


# ── Wikipedia ─────────────────────────────────────────────────────────────────
def get_wikipedia_tool() -> WikipediaQueryRun:
    """Wikipedia lookup — great for background / factual context."""
    return WikipediaQueryRun(
        api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500),
        description=(
            "Look up background information on a topic from Wikipedia. "
            "Best for concepts, history, or definitions — NOT for breaking news. "
            "Input: the topic or entity name."
        ),
    )


# ── Finance helpers ───────────────────────────────────────────────────────────
@tool
def calculate_roi(investment: float, returns: float) -> str:
    """
    Calculate Return on Investment (ROI) percentage.
    Args:
        investment: Initial amount invested (numeric).
        returns:    Final value or total return (numeric).
    """
    if investment <= 0:
        return "Error: investment must be greater than zero."
    roi = ((returns - investment) / investment) * 100
    verdict = "profit" if roi >= 0 else "loss"
    return (
        f"ROI: {roi:+.2f}%  →  "
        f"A {verdict} of ${abs(returns - investment):,.2f} "
        f"on a ${investment:,.2f} investment."
    )


@tool
def compound_growth(principal: float, annual_rate_pct: float, years: int) -> str:
    """
    Calculate compound growth over time.
    Args:
        principal:        Starting amount in dollars.
        annual_rate_pct:  Annual growth rate as a percentage (e.g. 8 for 8%).
        years:            Number of years to compound.
    """
    if years <= 0:
        return "Error: years must be a positive integer."
    rate = annual_rate_pct / 100
    final = principal * (1 + rate) ** years
    gain = final - principal
    return (
        f"After {years} year(s) at {annual_rate_pct}% annual growth:\n"
        f"  Final value : ${final:,.2f}\n"
        f"  Total gain  : ${gain:,.2f}  ({(gain/principal)*100:.1f}% total return)"
    )


# ── Utility ───────────────────────────────────────────────────────────────────
@tool
def get_current_date(_: str = "") -> str:
    """
    Return today's date and UTC time.
    Useful when you need to anchor research to the current moment.
    Input: ignored — pass an empty string or anything.
    """
    now = datetime.datetime.utcnow()
    return f"Current UTC date/time: {now.strftime('%Y-%m-%d %H:%M')} UTC"


@tool
def summarise_json(raw_json: str) -> str:
    """
    Pretty-print a JSON string so it is easier to read.
    Args:
        raw_json: A JSON-encoded string.
    """
    try:
        parsed = json.loads(raw_json)
        return json.dumps(parsed, indent=2)
    except json.JSONDecodeError as exc:
        return f"Invalid JSON: {exc}"


# ── Tool registry ─────────────────────────────────────────────────────────────
def get_all_tools() -> list:
    """Return the full tool list wired up and ready for AgentExecutor."""
    return [
        web_search,
        get_wikipedia_tool(),
        calculate_roi,
        compound_growth,
        get_current_date,
        summarise_json,
    ]