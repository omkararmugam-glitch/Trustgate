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
def usage() -> None:
    """Show LLM calls, cache hits, tokens and spend from the usage log."""
    from trustgate.llm_client import usage_summary

    typer.echo(json.dumps(usage_summary(), indent=2))


def main() -> None:  # console_script target
    app()


if __name__ == "__main__":
    main()
