#!/usr/bin/env python3
"""
main.py — CLI entry point for the Week 1 ReAct Research Agent.

Usage
-----
    # Interactive REPL (default — uses Ollama/llama3)
    python main.py

    # One-shot query
    python main.py --query "What are the top 3 NFT projects in 2026?"

    # Structured report (no tool loop, direct schema output)
    python main.py --mode structured --query "Latest LangGraph features"

    # Opt-in to OpenAI instead of Ollama
    USE_OPENAI=1 python main.py

Environment variables (set in .env)
-------------------------------------
    OLLAMA_MODEL     Local model to use       (default: llama3)
    OLLAMA_BASE_URL  Ollama server address    (default: http://localhost:11434)
    USE_OPENAI       Set to 1 to use OpenAI   (default: 0)
    OPENAI_API_KEY   Required only when USE_OPENAI=1
    OPENAI_MODEL     OpenAI model name        (default: gpt-4o-mini)
"""

import argparse
import os
import sys
import textwrap

# ── Load .env file FIRST — before any os.getenv() calls ──────────────────────
from dotenv import load_dotenv
load_dotenv()  # reads .env from the current working directory


# ── Validate environment ──────────────────────────────────────────────────────
def _check_env() -> None:
    use_openai = os.getenv("USE_OPENAI", "0") == "1"
    if use_openai and not os.getenv("OPENAI_API_KEY"):
        print(
            "\n[ERROR] USE_OPENAI=1 is set but OPENAI_API_KEY is missing.\n"
            "Add it to your .env file:\n"
            "    OPENAI_API_KEY=sk-...\n\n"
            "Or remove USE_OPENAI=1 to use the default local Ollama model.\n",
            file=sys.stderr,
        )
        sys.exit(1)


# ── Pretty printer ────────────────────────────────────────────────────────────
def _print_banner() -> None:
    model = os.getenv("OLLAMA_MODEL", "llama3")
    use_openai = os.getenv("USE_OPENAI", "0") == "1"
    active = os.getenv("OPENAI_MODEL", "gpt-4o-mini") if use_openai else model
    backend = "OpenAI" if use_openai else "Ollama"
    print(
        "\n"
        "╔══════════════════════════════════════════════════╗\n"
        "║   Week 1 Capstone — CLI Research Agent (ReAct)  ║\n"
        "║   Projects 1.1 · 1.2 · 1.3 · 1.4 combined      ║\n"
        "╚══════════════════════════════════════════════════╝\n"
        f"  Backend : {backend}  |  Model: {active}\n\n"
        "Type your research question and press Enter.\n"
        "Commands:  :quit  :tools  :structured <query>\n"
    )


def _print_result(result: dict) -> None:
    print("\n" + "─" * 52)
    print("🔍  FINAL ANSWER")
    print("─" * 52)
    wrapped = textwrap.fill(result["output"], width=72, subsequent_indent="  ")
    print(wrapped)
    steps = result.get("intermediate_steps", [])
    if steps:
        print(f"\n[{len(steps)} reasoning step(s) taken]")
    print("─" * 52 + "\n")


def _print_structured(report) -> None:
    print("\n" + "─" * 52)
    print("📋  STRUCTURED REPORT")
    print("─" * 52)
    print(report.model_dump_json(indent=2))
    print("─" * 52 + "\n")


def _list_tools() -> None:
    from agent.tools import get_all_tools
    tools = get_all_tools()
    print("\n📦  Available tools:")
    for t in tools:
        print(f"  • {t.name:25s}  {t.description.splitlines()[0]}")
    print()


# ── Core run functions ────────────────────────────────────────────────────────
def run_react(query: str, verbose: bool) -> None:
    from agent.agent import build_react_agent
    executor = build_react_agent(verbose=verbose)
    result = executor.invoke({"input": query})
    _print_result(result)


def run_structured(query: str) -> None:
    from agent.agent import build_structured_agent
    chain = build_structured_agent()
    report = chain.invoke(query)
    _print_structured(report)


# ── CLI argument parsing ──────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Week 1 ReAct CLI Research Agent",
    )
    parser.add_argument("--query", "-q", type=str, default=None,
                        help="Run a single query then exit.")
    parser.add_argument("--mode", "-m", choices=["react", "structured"],
                        default="react",
                        help="'react' = tool loop (default). 'structured' = typed schema.")
    parser.add_argument("--verbose", "-v", action="store_true", default=False,
                        help="Print full Thought/Action/Observation trace.")
    return parser.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    _check_env()
    args = parse_args()

    if args.query:
        if args.mode == "structured":
            run_structured(args.query)
        else:
            run_react(args.query, verbose=args.verbose)
        return

    _print_banner()

    while True:
        try:
            user_input = input("You › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in (":quit", ":exit", "exit", "quit"):
            print("Goodbye!")
            break
        if user_input.lower() == ":tools":
            _list_tools()
            continue
        if user_input.lower().startswith(":structured "):
            run_structured(user_input[len(":structured "):].strip())
            continue

        run_react(user_input, verbose=args.verbose)


if __name__ == "__main__":
    main()