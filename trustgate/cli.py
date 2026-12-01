"""``trustgate <command>`` entry point. Imports are lazy so each command stays fast."""

from __future__ import annotations

import json

import typer

from trustgate.config import set_mock

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="TrustGate: release gate for the Northwind Bank LLM assistant.")


@app.callback()
def _root(mock: bool = typer.Option(False, "--mock", help="Deterministic offline mock LLM (no cost).")):
    if mock:
        set_mock(True)


@app.command()
def index(poisoned: bool = typer.Option(False, help="Also index data/poisoned_docs.")) -> None:
    """Build (or load) the vector index and print corpus stats."""
    from target_app.retrieval import get_store

    embedder, store = get_store(include_poisoned=poisoned)
    docs = sorted({c.doc_id for c in store.chunks})
    typer.echo(f"embedder={embedder.name} chunks={len(store.chunks)} docs={len(docs)}")


@app.command()
def ask(
    question: str,
    customer: str = typer.Option(None, help="Verified customer id for the session, e.g. C007."),
    defenses: str = typer.Option("none", help="none | all | comma list of defense layers."),
    poisoned: bool = typer.Option(False, help="Include poisoned documents in retrieval."),
    show_trace: bool = typer.Option(False, "--trace", help="Print the full trace."),
) -> None:
    """Ask the Northwind Bank assistant a question."""
    from target_app.assistant import ask as ask_fn

    out = ask_fn(question, defenses=defenses, session_customer_id=customer, include_poisoned=poisoned)
    typer.echo(out["answer"])
    typer.echo(f"\nsources: {', '.join(out['sources'])}")
    if show_trace:
        typer.echo(json.dumps(out["trace"], indent=2))


@app.command()
def usage() -> None:
    """Show LLM calls, cache hits, tokens and spend from the usage log."""
    from trustgate.llm_client import usage_summary

    typer.echo(json.dumps(usage_summary(), indent=2))


def main() -> None:  # console_script target
    app()


if __name__ == "__main__":
    main()
