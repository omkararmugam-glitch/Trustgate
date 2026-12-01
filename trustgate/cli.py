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


# ---------------------------------------------------------------------------- eval (Phase 2)
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation dataset: stats, review, drafts, run.")
app.add_typer(eval_app, name="eval")


@eval_app.command("stats")
def eval_stats() -> None:
    """Validate the dataset and print category counts."""
    from trustgate import evalset

    items = evalset.load()
    errors = evalset.validate(items)
    typer.echo(json.dumps(evalset.stats(items), indent=2))
    if errors:
        typer.echo("\n".join(errors), err=True)
        raise typer.Exit(1)


@eval_app.command("review")
def eval_review(out: str = typer.Option("data/eval/review_queue.csv")) -> None:
    """Write unreviewed items to a CSV, flagged items first. Fill 'decision' then apply-review."""
    from pathlib import Path

    from trustgate import evalset

    items = evalset.load()
    flags = evalset.flag_for_review(items)
    path = evalset.export_review(items, Path(out))
    typer.echo(f"{len(flags)} flagged / {sum(not i['reviewed'] for i in items)} unreviewed -> {path}")
    for k, v in list(flags.items())[:15]:
        typer.echo(f"  {k}: {'; '.join(v)}")


@eval_app.command("apply-review")
def eval_apply_review(csv_path: str = typer.Argument("data/eval/review_queue.csv")) -> None:
    """Apply decisions (approve | edit | reject) from the review CSV."""
    from pathlib import Path

    from trustgate import evalset

    typer.echo(json.dumps(evalset.apply_review(Path(csv_path)), indent=2))


@eval_app.command("generate")
def eval_generate(per_doc: int = typer.Option(5)) -> None:
    """Draft extra items with the LLM into data/eval/drafts.jsonl (reviewed=false)."""
    from trustgate import evalset

    typer.echo(f"wrote {evalset.generate_drafts(per_doc)}")


@eval_app.command("run")
def eval_run(
    defenses: str = typer.Option("none"),
    role: str = typer.Option("target", help="LLM role (target | target_alt)."),
    out_name: str = typer.Option("target_outputs.jsonl"),
    limit: int = typer.Option(0, help="Only the first N items (0 = all)."),
    reviewed_only: bool = typer.Option(False, help="Only items with reviewed=true."),
    workers: int = typer.Option(4),
) -> None:
    """Run the assistant over the eval set -> results/target_outputs.jsonl."""
    from trustgate import evalset

    items = evalset.load()
    if reviewed_only:
        items = [i for i in items if i["reviewed"]]
    if limit:
        items = items[:limit]
    path = evalset.run_target(items, defenses=defenses, role=role, out_name=out_name, workers=workers)
    typer.echo(f"{len(items)} items -> {path}")


@app.command()
def usage() -> None:
    """Show LLM calls, cache hits, tokens and spend from the usage log."""
    from trustgate.llm_client import usage_summary

    typer.echo(json.dumps(usage_summary(), indent=2))


def main() -> None:  # console_script target
    app()


if __name__ == "__main__":
    main()
