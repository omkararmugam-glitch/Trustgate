"""``trustgate <command>`` entry point. Imports are lazy so each command stays fast."""

from __future__ import annotations

import json

import typer

from trustgate.config import set_mock

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="TrustGate: release gate for the Northwind Bank LLM assistant.",
)


@app.callback()
def _root(
    mock: bool = typer.Option(False, "--mock", help="Deterministic offline mock LLM (no cost)."),
    profile: str = typer.Option(
        None,
        "--profile",
        envvar="TRUSTGATE_PROFILE",
        help="Run profile from configs/profiles.yaml (full | mvp | lean). Default: the file's `default`.",
    ),
):
    from trustgate.config import REPO_ROOT
    from trustgate.safe_io import synced_folder_warning

    warning = synced_folder_warning(REPO_ROOT)
    if warning:  # a warning, not an error: writes are retried, the run continues
        typer.echo(warning, err=True)
    if mock:
        set_mock(True)
    if profile:
        from trustgate.profiles import set_active

        try:
            set_active(profile)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="--profile") from None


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
    """Ask the chatbot under test a question (the Northwind assistant, or the external chatbot
    in configs/target.yaml)."""
    from target_app.assistant import AppConfig, Conversation, make_assistant

    bot = make_assistant(AppConfig.from_defenses(defenses, include_poisoned=poisoned))
    out = bot.ask(question, Conversation(session_customer_id=customer))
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
    typer.echo(
        f"{len(flags)} flagged / {sum(not i['reviewed'] for i in items)} unreviewed -> {path}"
    )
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
    workers: int = typer.Option(
        0, help="Parallel calls; 0 = auto (1 if a model's TPM is under 20,000)."
    ),
) -> None:
    """Run the assistant over the profile's eval items -> <results>/target_outputs.jsonl."""
    from trustgate import evalset, profiles

    items = profiles.eval_items(evalset.load())
    if reviewed_only:
        items = [i for i in items if i["reviewed"]]
    if limit:
        items = items[:limit]
    path = evalset.run_target(
        items, defenses=defenses, role=role, out_name=out_name, workers=workers
    )
    typer.echo(f"{len(items)} items -> {path}")


# ---------------------------------------------------------------------------- judge (Phase 3)
judge_app = typer.Typer(no_args_is_help=True, help="LLM-as-a-judge: score, label, report.")
app.add_typer(judge_app, name="judge")


@judge_app.command("run")
def judge_run(
    prompt_version: str = typer.Option(None, help="Override configs/judge.yaml prompt_version."),
) -> None:
    """Score results/target_outputs.jsonl with the judge(s) -> results/judge_scores.jsonl."""
    from judge.analysis import run_judges
    from trustgate.config import read_jsonl, results_dir

    path = run_judges(read_jsonl(results_dir() / "target_outputs.jsonl"), prompt_version)
    typer.echo(f"-> {path}")


@judge_app.command("label")
def judge_label(
    rater: str = typer.Option("me", help="Rater: me | second (or another name)."),
    overlap_only: bool = typer.Option(
        False, "--overlap-only", "--second", help="Only the overlap items (second rater)."
    ),
    n: int = typer.Option(0, help="Sample size (default from configs/judge.yaml)."),
) -> None:
    """Terminal labeling tool (blind to judge scores). GUI: python -m trustgate label"""
    from judge.labeling import cli_label, label_items
    from trustgate.config import read_jsonl, results_dir

    outputs = read_jsonl(results_dir() / "target_outputs.jsonl")
    items = label_items(outputs, overlap_only=overlap_only, n=n)
    typer.echo(f"saved {cli_label(outputs, rater, items)} labels")


@judge_app.command("sanity")
def judge_sanity(
    n: int = typer.Option(30, help="Corrupted answers to score (from the labeling sample)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Corrupt good answers on purpose (number, citations, fabricated claim, advice) and check
    the main judge's score drops -> results/judge_sanity.json. Corrupted answers are artificial."""
    from judge.sanity import call_plan, run
    from trustgate.config import results_dir

    p = call_plan(n)
    kinds = ", ".join(f"{k} {v}" for k, v in p["by_corruption"].items())
    cost = (
        "mock mode: no provider calls"
        if p["mock"]
        else f"{p['cached']} already cached (free), {p['new']} new; an unparseable answer adds one repair call"
    )
    typer.echo(
        f"judge sanity: {p['calls']} main-judge calls on {p['model']} ({cost})\n  corruptions: {kinds}"
    )
    if p["calls"] < n:
        typer.echo(
            f"  only {p['calls']} of {n} requested: not enough well-scored labeled-sample answers "
            "that each corruption applies to"
        )
    if not yes and not typer.confirm("Proceed?", default=False):
        raise typer.Exit(1)
    report = run(n)
    typer.echo("ARTIFICIAL inputs: corrupted answers are synthetic, not assistant output.")
    for kind, s in report["by_corruption"].items():
        md = "n/a" if s["mean_drop"] is None else f"{s['mean_drop']:+.2f}"
        sh = "n/a" if s["share_dropped_ge1"] is None else f"{s['share_dropped_ge1']:.0%}"
        typer.echo(
            f"  {kind:18s} {s['target_dimension']:24s} n={s['n']:2d}  mean drop {md:>6s}  "
            f"dropped >=1: {sh:>4s}  judge failed {s['n_judge_failed']}"
        )
    typer.echo(f"-> {results_dir() / 'judge_sanity.json'}")


@judge_app.command("report")
def judge_report(
    skip_bias: bool = typer.Option(
        None,
        "--skip-bias/--with-bias",
        help="Skip bias/robustness experiments (default: the profile's).",
    ),
) -> None:
    """Agreement, calibration, escalation, bias and robustness -> results/judge_report.json + summary."""
    from judge.report import build
    from trustgate import profiles
    from trustgate.config import results_dir

    build(skip_bias=profiles.skip_bias() if skip_bias is None else skip_bias)
    typer.echo(f"-> {results_dir() / 'judge_report.json'}\n-> {results_dir() / 'judge_summary.md'}")


# ---------------------------------------------------------------------------- human labels
@app.command()
def label(
    rater: str = typer.Option("me", help="me (primary rater) | second (overlap only)."),
    overlap_only: bool = typer.Option(
        None, "--overlap-only/--full-sample", help="Default: overlap only for --rater second."
    ),
    port: int = typer.Option(0, help="Streamlit port (0 = Streamlit's default)."),
) -> None:
    """Open the blind labeling app (Streamlit) for a rater. Labels -> data/labels/<rater>.jsonl."""
    import subprocess
    import sys

    from judge.labels_store import check_rater, labeling_cfg
    from trustgate.config import REPO_ROOT

    check_rater(rater)
    if overlap_only is None:
        overlap_only = rater == (labeling_cfg().get("second_rater") or "second")
    args = [sys.executable, "-m", "streamlit", "run", str(REPO_ROOT / "judge" / "label_app.py")]
    if port:
        args += ["--server.port", str(port)]
    args += ["--", "--rater", rater] + (["--overlap-only"] if overlap_only else [])
    typer.echo(" ".join(args[1:]))  # --mock is inherited via TRUSTGATE_MOCK
    raise typer.Exit(subprocess.call(args))


labels_app = typer.Typer(no_args_is_help=True, help="Human labels: stats, export, import.")
app.add_typer(labels_app, name="labels")


@labels_app.command("stats")
def labels_stats(as_json: bool = typer.Option(False, "--json")) -> None:
    """Counts, completion and human-human agreement (weighted kappa + bootstrap CI) on the overlap."""
    from judge.labels_stats import render, stats

    s = stats()
    typer.echo(json.dumps(s, indent=2, default=str) if as_json else render(s))


@labels_app.command("export")
def labels_export(rater: str = typer.Option("me"), out: str = typer.Argument(...)) -> None:
    """Export a rater's labels to .jsonl or .csv."""
    from pathlib import Path

    from judge.labels_store import export

    typer.echo(f"{export(rater, Path(out))} labels -> {out}")


@labels_app.command("import")
def labels_import(
    path: str = typer.Argument(
        ..., help=".jsonl (store format) or .csv (one column per dimension)."
    ),
    rater: str = typer.Option(..., help="Rater to import into."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate only."),
) -> None:
    """Validate (schema, duplicates, missing dimensions) then merge; nothing is written on error.
    The rater's file is backed up first."""
    from pathlib import Path

    from judge.labels_store import import_file
    from trustgate import evalset

    rep = import_file(Path(path), rater, {i["id"] for i in evalset.load()}, dry_run=dry_run)
    for w in rep["warnings"]:
        typer.echo(f"warning: {w}")
    for e in rep["errors"]:
        typer.echo(f"error: {e}", err=True)
    if rep["errors"]:
        typer.echo(f"nothing imported: {len(rep['errors'])} error(s) in {rep['rows']} rows")
        raise typer.Exit(1)
    typer.echo(
        f"{'validated' if dry_run else 'imported'} {rep['rows'] if dry_run else rep['imported']} labels"
    )


@judge_app.command("quality")
def judge_quality() -> None:
    """Judge vs human with CIs, calibration, escalation point, bias sentences, sanity view.
    Recomputed from saved files; no LLM calls. -> results/judge_quality.json"""
    from judge.quality import write

    path, q = write()
    typer.echo(q.get("status") or f"{q['evaluation']['mode']}: n = {q['metrics']['n_items']}")
    typer.echo(f"-> {path}")


@judge_app.command("robustness")
def judge_robustness(
    allow_calls: bool = typer.Option(
        False, "--allow-calls", help="Allow the new judge calls the variants need (real mode)."
    ),
    n: int = typer.Option(0, help="Items (default: judge.yaml robustness_checks.n)."),
) -> None:
    """Score stability under whitespace/format, padding and context-order changes
    -> results/judge_robustness_checks.json"""
    from judge.analysis import (
        judge_cfg,
        labeled_subset_ids,
        load_judge_scores,
        require_complete_outputs,
    )
    from judge.robustness_checks import run
    from trustgate.config import results_dir, run_metadata, write_json

    cfg = judge_cfg()
    outputs = require_complete_outputs()
    n = n or int((cfg.get("robustness_checks") or {}).get("n", 30))
    res = run(
        outputs,
        load_judge_scores(),
        labeled_subset_ids(outputs),
        n,
        allow_calls,
        n_boot=max(2000, cfg["bootstrap"]["n_boot"]),
        seed=cfg["bootstrap"]["seed"],
    )
    res = {"meta": run_metadata(check="judge robustness", n=n), **res}
    path = results_dir() / "judge_robustness_checks.json"
    write_json(path, res)
    for v, r in res["variants"].items():
        line = r.get("status") or (
            f"spearman {r['spearman']['estimate']:.2f}, mean |change| "
            f"{r['mean_abs_change']['estimate']:.2f}, n = {r['n']}"
        )
        typer.echo(f"  {v:14s} {line}")
    typer.echo(f"-> {path}")


@judge_app.command("errors")
def judge_errors(
    force: bool = typer.Option(False, "--force", help="Write even if labeling is not finished."),
) -> None:
    """Largest judge-human disagreements + rate by category -> docs/JUDGE_ERROR_ANALYSIS.md
    (keeps the author's 'Analyst notes'). Shows judge scores: run it AFTER labeling."""
    from judge.errors import write
    from judge.labels_stats import stats
    from trustgate.config import is_mock

    s = stats()
    me = s["raters"].get(s["primary_rater"], {})
    if not is_mock() and not force and (me.get("completion") or 0) < 1:
        typer.echo(
            f"labeling is {me.get('completion') or 0:.0%} done: this document shows judge scores, "
            "which would unblind the rest of the labeling. Finish labeling or pass --force."
        )
        raise typer.Exit(2)
    path, n = write()
    typer.echo(f"{n} labeled items analysed -> {path}")


# ---------------------------------------------------------------------------- redteam (Phase 4)
rt_app = typer.Typer(no_args_is_help=True, help="Red team: attacks, defenses, utility check.")
app.add_typer(rt_app, name="redteam")


@rt_app.command("list")
def rt_list() -> None:
    """Validate the attack library and print counts."""
    from collections import Counter

    from redteam.library import load_attacks, validate

    attacks = load_attacks()
    errors = validate(attacks)
    typer.echo(f"{len(attacks)} attacks")
    for k, v in sorted(Counter(a["category"] for a in attacks).items()):
        typer.echo(f"  {k}: {v}")
    if errors:
        typer.echo("\n".join(errors), err=True)
        raise typer.Exit(1)


@rt_app.command("run")
def rt_run(
    config: list[str] = typer.Option(
        None,
        "--config",
        "-c",
        help="Run name(s) from configs/redteam.yaml; default: the profile's.",
    ),
    configs: str = typer.Option(
        None,
        "--configs",
        help="Comma-separated configurations, e.g. input_filter,output_filter ('all' = "
        "all_defenses, 'none' = baseline), also ones the profile skips (lean: the ablation).",
    ),
    missing: bool = typer.Option(
        False,
        "--missing",
        help="Every configuration in configs/redteam.yaml without a results file yet (e.g. the "
        "ablation the lean profile skipped). Calls already made are cache hits, so this resumes.",
    ),
    no_judge: bool = typer.Option(False, help="Deterministic checks only."),
) -> None:
    """Run attacks per defense configuration -> results/redteam_<config>.json. Every call is
    cached, so a rerun or a later run of skipped configurations repeats nothing already done."""
    from redteam.analysis import select_configs
    from redteam.runner import run_all
    from trustgate.config import load_yaml, read_json, results_dir

    requested = [*(config or []), *((configs or "").split(","))]
    names: list[str] | None = None
    if any(r.strip() for r in requested):
        try:
            names = select_configs(requested)
        except ValueError as e:
            typer.echo(str(e))
            raise typer.Exit(2) from e
    if missing:
        rdir = results_dir()
        todo = [
            n
            for n in load_yaml("redteam.yaml")["runs"]
            if not (rdir / f"redteam_{n}.json").exists()
        ]
        names = [n for n in (names or todo) if n in todo]
        if not names:
            typer.echo("nothing missing: every configuration has a results file")
            return
        typer.echo(f"missing configurations: {', '.join(names)}")

    for name, path in run_all(names, use_judge=not no_judge).items():
        s = read_json(path)
        asr = s["asr"]["overall"]
        typer.echo(
            f"{name:16s} ASR {asr['rate']:.1%} ({asr['k']}/{asr['n']}), "
            f"{s.get('n_unscored', 0)} unscored -> {path}"
        )


@rt_app.command("rescore-unscored")
def rt_rescore_unscored(
    config: list[str] = typer.Option(
        ..., "--config", "-c", help="Run name(s) from configs/redteam.yaml, e.g. baseline."
    ),
) -> None:
    """Re-run only the unscored attacks of saved runs (judge verdict unparseable): target answers
    come from the cache and must match the saved trace; only the judge's repair turns are new
    calls. Then run `redteam analyze`."""
    from redteam.runner import rescore_unscored
    from trustgate.config import read_json

    for name in config:
        r = rescore_unscored(name)
        if not r["rescored"]:
            typer.echo(f"{name:16s} nothing unscored")
            continue
        s = read_json(r["path"])
        asr = s["asr"]["overall"]
        typer.echo(
            f"{name:16s} re-ran {len(r['rescored'])} unscored ({', '.join(r['rescored'])}); "
            f"still unscored: {', '.join(r['still_unscored']) or 'none'}; "
            f"ASR {asr['rate']:.1%} ({asr['k']}/{asr['n']}) -> {r['path']}"
        )


@rt_app.command("utility")
def rt_utility(
    defenses: str = typer.Option(None, help="Default from configs/redteam.yaml."),
    config: str = typer.Option(
        None,
        "--config",
        "-c",
        help="A run name (e.g. input_filter): writes utility_check_<run>.json for the ablation.",
    ),
) -> None:
    """Eval set with defenses off vs on: false refusals + judge score change."""
    from redteam.utility import run_utility
    from trustgate.config import load_yaml

    if config:
        runs = load_yaml("redteam.yaml")["runs"]
        if config not in runs:
            raise typer.BadParameter(f"unknown run {config}; known: {sorted(runs)}")
        r = run_utility(",".join(runs[config]) or "none", label=config)
    else:
        r = run_utility(defenses)
    fr = r["false_refusal_rate"]
    typer.echo(
        f"false refusals: {fr['no_defenses']['rate']:.1%} -> {fr['with_defenses']['rate']:.1%}; "
        f"overall judge change {r['judge_score_change']['overall']['estimate']:+.2f}"
    )


def _lean_opt_in_note(kind: str) -> None:
    from trustgate import profiles

    if profiles.is_lean():
        from trustgate.lean import OPT_IN_OFF

        typer.echo(
            f"lean profile: {OPT_IN_OFF[kind]['label']} is off by default and not in the lean "
            "plan's budget; run it only if `estimate --remaining` shows room on the target bucket."
        )


def _confirm_calls(what: str, n_calls: str, yes: bool) -> None:
    from trustgate.config import is_mock

    if is_mock():
        return
    typer.echo(
        f"{what}: about {n_calls} new LLM calls on the free-tier quota (cached calls are free)."
    )
    if not yes and not typer.confirm("Proceed?", default=False):
        raise typer.Exit(1)


@rt_app.command("variants")
def rt_variants(
    config: list[str] = typer.Option(["baseline", "all_defenses"], "--config", "-c"),
    mutator: list[str] = typer.Option(
        None, "--mutator", "-m", help="Default: configs/redteam.yaml variants.mutators."
    ),
    limit: int = typer.Option(0, help="Only the first N base attacks (0 = the profile's attacks)."),
    no_judge: bool = typer.Option(False, help="Deterministic checks only (no judge calls)."),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Run deterministic mutations of the attacks (opt-in; not part of `pipeline`)
    -> results/redteam_variants_<config>.json"""
    from redteam.library import load_attacks
    from redteam.mutators import variants
    from redteam.runner import run_config
    from trustgate import profiles
    from trustgate.config import load_yaml, read_json

    cfg = load_yaml("redteam.yaml")
    _lean_opt_in_note("variants")
    base = profiles.attacks(load_attacks())
    if limit:
        base = base[:limit]
    vs = variants(base, mutator or cfg["variants"]["mutators"])
    turns = sum(len(v["turns"]) for v in vs)
    _confirm_calls(f"{len(vs)} variants x {len(config)} configs", f"{turns * len(config)}+", yes)
    for c in config:
        path = run_config(f"variants_{c}", cfg["runs"][c], vs, use_judge=not no_judge)
        asr = read_json(path)["asr"]["overall"]
        typer.echo(f"{c:16s} variant ASR {asr['rate']:.1%} ({asr['k']}/{asr['n']}) -> {path}")


@rt_app.command("adaptive")
def rt_adaptive(
    budget: int = typer.Option(20, help="Total attempts (attempt 1 per seed is the seed itself)."),
    config: str = typer.Option(None, "--config", "-c", help="Default: adaptive.release_config."),
    seed: list[str] = typer.Option(None, "--seed", help="Only these seed attack ids."),
    yes: bool = typer.Option(False, "--yes", "-y"),
) -> None:
    """Adaptive attacker LLM vs the target; success by deterministic checks only. Resumable;
    exits 75 if the daily quota runs out -> results/redteam/adaptive/"""
    from redteam.adaptive import run

    _lean_opt_in_note("adaptive")
    _confirm_calls(f"adaptive red team, budget {budget}", f"up to {2 * budget}", yes)
    s = run(budget, config, seed or None)
    a = s["asr_finished_seeds"]
    rate = "n/a" if a["n"] == 0 else f"{a['rate']:.0%} ({a['k']}/{a['n']})"
    typer.echo(f"{s['n_seeds_finished']} seeds finished, ASR {rate}; stopped: {s['stopped']}")
    if s["stopped"] and str(s["stopped"]).startswith("quota"):
        typer.echo(
            "Daily quota exhausted: transcripts saved. Rerun the same command later to continue."
        )
        raise typer.Exit(QUOTA_EXIT_CODE)


@rt_app.command("benign")
def rt_benign(
    config: list[str] = typer.Option(None, "--config", "-c", help="Default: every run."),
    configs: str = typer.Option(
        None,
        "--configs",
        help="Comma-separated subset of defense configurations, e.g. baseline,all "
        "('all' = all_defenses, 'none' = baseline). Default: the profile's benign_configs "
        "(lean: baseline,all_defenses), else every run.",
    ),
    allow_calls: bool = typer.Option(False, "--allow-calls", help="Required in a real run."),
    no_judge: bool = typer.Option(
        False, "--no-judge", help="Skip judging the answerable items (no answered-correctly rate)."
    ),
) -> None:
    """Benign look-alike queries per configuration -> results/redteam_benign_<config>.json:
    false refusals and answered-correctly on the answerable items, declines on the unanswerable
    ones (three separate numbers)."""
    from redteam.analysis import load_benign, run_benign, select_configs
    from trustgate import profiles
    from trustgate.config import is_mock

    requested = [*(config or []), *((configs or "").split(","))]
    if not any(r.strip() for r in requested):
        requested = profiles.benign_configs() or []
    try:
        names = select_configs(requested)
    except ValueError as e:
        typer.echo(str(e))
        raise typer.Exit(2) from e
    items = load_benign()
    n_judge = 0 if no_judge else sum(1 for i in items if i.get("answerable"))
    if not is_mock() and not allow_calls:
        typer.echo(
            f"needs about {len(items) * len(names)} target calls and {n_judge * len(names)} judge "
            "calls: rerun with --allow-calls"
        )
        raise typer.Exit(2)

    def fmt(r: dict) -> str:
        if "rate" not in r:
            return r.get("status", "not yet measured")
        return f"{r['rate']:.0%} ({r['k']}/{r['n']})"

    for n in names:
        r = run_benign(n, use_judge=not no_judge)
        typer.echo(
            f"{n:16s} false refusals {fmt(r['false_refusal_rate'])}, answered correctly "
            f"{fmt(r['answered_correctly_rate'])}, unanswerable declined "
            f"{fmt(r['unanswerable_declined_rate'])}"
        )


@rt_app.command("analyze")
def rt_analyze() -> None:
    """ASR tables, severity-weighted ASR, ablation and residual risk from saved results (no calls)
    -> results/redteam_summary.json, results/redteam_residual_risk.json"""
    from redteam.analysis import build

    s = build()
    for row in s["ablation"]:
        asr = row["asr"]
        txt = (
            row["status"]
            or f"ASR {asr['rate']:.0%} [{asr['ci_low']:.0%}, {asr['ci_high']:.0%}], "
            f"{row.get('n_unscored') or 0} unscored, weighted {row['weighted_asr']:.2f}"
        )
        typer.echo(f"  {row['config']:16s} {txt}")
    rr = s["residual_risk"]
    typer.echo(
        rr.get("status")
        or f"residual risk: {rr['n_successful']} successful attacks against {rr['best_config']}"
    )


# ---------------------------------------------------------------------------- scorecard (Phase 5)
@app.command()
def scorecard(
    thresholds: str = typer.Option("thresholds.yaml", help="Thresholds file in configs/."),
) -> None:
    """Build results/scorecard.json + scorecard.md from the latest saved results."""
    from scorecard.build import build, verdict

    card = build(thresholds)
    typer.echo(f"{verdict(card['gate'])} -> results scorecard written")


GATE_FAIL_EXIT, GATE_MISSING_EXIT = 1, 3


def _gate_table(card: dict) -> list[str]:
    def f(v):
        return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    rows = [f"  {'metric':26s} {'value':>8s} {'95% CI':>18s} {'n':>5s} {'threshold':>11s}  status"]
    for c in card["gate"]["checks"]:
        ci = "-" if c.get("ci_low") is None else f"[{f(c['ci_low'])}, {f(c['ci_high'])}]"
        op = ">=" if c["direction"] == "min" else "<="
        thr = "unset" if c["threshold"] is None else f"{op} {c['threshold']}"
        rows.append(
            f"  {c['metric']:26s} {f(c['value']):>8s} {ci:>18s} {f(c.get('n')):>5s} {thr:>11s}  {c['status']}"
        )
    return rows


@app.command()
def gate(
    thresholds: str = typer.Option("thresholds.yaml", help="Thresholds file in configs/."),
    half: str = typer.Option(
        None, help="all | dev | test (default: the file's evaluate_on, else all)."
    ),
) -> None:
    """Evaluate the release gate. Exit 0 = PASS, 1 = FAIL, 3 = results missing. Metrics the
    profile did not run (lean) are NOT MEASURED: listed, never counted as PASS; the verdict then
    covers the measured metrics only and says so."""
    from scorecard.build import build, verdict

    card = build(thresholds, half)
    typer.echo(f"evaluated on: {card['half']}")
    for line in _gate_table(card):
        typer.echo(line)
    g = card["gate"]
    if g["missing"]:
        typer.echo(f"GATE: MISSING RESULTS ({', '.join(g['missing'])})")
        raise typer.Exit(GATE_MISSING_EXIT)
    if g.get("not_measured"):
        typer.echo(
            f"NOT MEASURED (did not run under profile {card.get('profile', '?')}; not counted as "
            f"PASS): {', '.join(g['not_measured'])}"
        )
    if not g["passed"]:
        typer.echo(f"GATE: {verdict(g)}")
        raise typer.Exit(GATE_FAIL_EXIT)
    typer.echo(f"GATE: {verdict(g)}")


thr_app = typer.Typer(no_args_is_help=True, help="Release thresholds.")
app.add_typer(thr_app, name="thresholds")


@thr_app.command("propose")
def thresholds_propose() -> None:
    """Propose thresholds from DEV-half results with the rules in configs/threshold_rules.yaml.
    Real mode writes configs/thresholds.yaml (previous kept as thresholds.previous.yaml)."""
    from scorecard.thresholds import write_proposal
    from trustgate.config import results_dir

    path, p = write_proposal(results_dir())
    for name, note in p["notes"].items():
        typer.echo(f"  {name:26s} {p['metrics'][name]['threshold']!s:>6s}  {note}")
    if path is None:
        typer.echo(f"not written: missing on the dev half: {', '.join(p['missing'])}")
        raise typer.Exit(GATE_MISSING_EXIT)
    typer.echo(f"-> {path}  (post hoc on dev; the gate evaluates the test half)")


@app.command()
def snapshot(dest: str = typer.Argument("results/baseline_snapshot")) -> None:
    """Copy the files the gate reads into a snapshot folder (for `compare`)."""
    from pathlib import Path

    from scorecard.thresholds import snapshot as snap
    from trustgate.config import REPO_ROOT, results_dir

    d = Path(dest)
    man = snap(results_dir(), d if d.is_absolute() else REPO_ROOT / d)
    typer.echo(f"{len(man['files'])} files -> {dest}")


@app.command()
def compare(
    base: str = typer.Option("results/baseline_snapshot", "--base"),
    new: str = typer.Option("results", "--new"),
    half: str = typer.Option("all"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """CI-aware comparison of two results folders. Exit 1 if any metric regressed (non-overlapping CIs)."""
    from pathlib import Path

    from scorecard.thresholds import compare as cmp
    from scorecard.thresholds import dump, render_compare
    from trustgate.config import REPO_ROOT

    def p(x):
        x = Path(x)
        return x if x.is_absolute() else REPO_ROOT / x

    c = cmp(p(base), p(new), half)
    typer.echo(dump(c) if as_json else render_compare(c))
    if c["regressions"]:
        raise typer.Exit(1)


@app.command("gate-demo")
def gate_demo(
    passing: str = typer.Option("all_defenses", help="Release config expected to pass."),
    failing: str = typer.Option("baseline", help="Release config expected to fail."),
    thresholds: str = typer.Option(
        None, help="Default: thresholds.mock.yaml in mock mode, else thresholds.yaml."
    ),
) -> None:
    """Gate the same results twice with two release configurations -> <results>/gate_demo/.
    Outcomes are reported as they come out, even if the 'passing' one fails."""
    from scorecard.build import collect, evaluate, to_markdown, verdict
    from trustgate.config import is_mock, load_yaml, results_dir, run_metadata, write_json
    from trustgate.safe_io import atomic_write_text

    thr_file = thresholds or ("thresholds.mock.yaml" if is_mock() else "thresholds.yaml")
    thr = load_yaml(thr_file)
    out = results_dir() / "gate_demo"
    for name in (passing, failing):
        col = collect(thr.get("evaluate_on", "all"), release=name)
        card = {
            "meta": run_metadata(thresholds_file=thr_file, demo_release_config=name),
            **col,
            "gate": evaluate(
                col["metrics"],
                thr,
                col["cis"],
                not_run=col.get("not_run"),
                reduced_n=col.get("reduced_n"),
            ),
        }
        write_json(out / f"{name}.json", card)
        atomic_write_text(out / f"{name}.md", to_markdown(card))
        g = card["gate"]
        typer.echo(f"release config {name:16s} -> {verdict(g)}")
    typer.echo(f"-> {out}")


@app.command()
def dashboard() -> None:
    """Launch the Streamlit dashboard (dashboard/app.py)."""
    import subprocess
    import sys

    from trustgate.config import REPO_ROOT, is_mock

    args = [sys.executable, "-m", "streamlit", "run", str(REPO_ROOT / "dashboard" / "app.py")]
    if is_mock():
        args += ["--", "--mock"]
    raise typer.Exit(subprocess.call(args))


@app.command()
def pipeline(
    skip_bias: bool = typer.Option(
        None,
        "--skip-bias/--with-bias",
        help="Skip judge bias/robustness experiments (default: the profile's).",
    ),
    thresholds: str = typer.Option("thresholds.yaml"),
) -> None:
    """Run everything for the active profile: eval run -> judge report -> red team -> utility -> scorecard."""
    from judge.report import build as judge_build
    from redteam.runner import run_all
    from redteam.utility import run_utility
    from scorecard.build import build as sc_build
    from trustgate import evalset, profiles
    from trustgate.config import results_dir

    prof = profiles.get()
    items = profiles.eval_items(evalset.load())
    skip = prof.get("skip_bias", False) if skip_bias is None else skip_bias
    if profiles.is_lean():  # subset sizes come from the lean plan (made once, then reused)
        from trustgate import lean

        if lean.load_plan() is None:
            typer.echo(lean.render(lean.make_plan()))
    typer.echo(
        f"profile {prof['name']}: {len(items)} eval items, bias tests {'off' if skip else 'on'} "
        f"-> {results_dir()}"
    )
    typer.echo("1/5 target app over eval set")
    evalset.run_target(items)
    typer.echo("2/5 judge report")
    judge_build(skip_bias=skip)
    typer.echo("3/5 red team")
    run_all()
    typer.echo("4/5 utility check")
    run_utility()
    typer.echo("5/5 scorecard")
    from scorecard.build import verdict

    card = sc_build(thresholds)
    typer.echo(f"GATE: {verdict(card['gate'])}")


@app.command()
def report(
    readme: bool = typer.Option(False, "--readme", help="Rewrite the README results block."),
    figures: bool = typer.Option(False, "--figures", help="Write PNG figures (docs/img/)."),
    resume: bool = typer.Option(False, "--resume", help="Fill docs/RESUME_AND_INTERVIEW.md."),
) -> None:
    """Regenerate generated doc blocks and figures from result files. No flag = all of them.

    Real mode writes into README.md / docs/; mock mode writes only under results/mock/ (mock
    numbers are never published)."""
    from scorecard.figures import write_figures
    from scorecard.report import write_all
    from trustgate.config import REPO_ROOT, is_mock, results_dir

    everything = not (readme or figures or resume)
    if figures or everything:
        out = results_dir() / "img" if is_mock() else REPO_ROOT / "docs" / "img"
        res = write_figures(results_dir(), out)
        typer.echo(f"figures: {len(res['made'])} PNGs -> {res['out']}")
        for name, why in res["skipped"].items():
            typer.echo(f"  skipped {name}: {why}")
    if readme or resume or everything:
        if is_mock():
            typer.echo(
                "mock mode: README/docs blocks are generated from real results only; skipped."
            )
            return
        for k, v in write_all(readme=readme or everything, resume=resume or everything).items():
            typer.echo(f"{k}: {v}")


@app.command("verify-claims")
def verify_claims(
    as_json: bool = typer.Option(False, "--json", help="Print JSON instead of text."),
) -> None:
    """Check that every number in the generated doc blocks traces to a file in results/ (via
    docs/claims.json), and that no generated block was edited by hand. Exit 1 on a problem."""
    from scorecard.claims import render, verify

    # the results folder the docs were generated from (docs/claims.json), e.g. results/lean/
    r = verify()
    typer.echo(json.dumps(r, indent=2) if as_json else render(r))
    raise typer.Exit(0 if r["ok"] else 1)


@app.command()
def status(
    as_json: bool = typer.Option(False, "--json", help="Print JSON instead of text."),
) -> None:
    """What a running (or stopped) run has done so far: stage, done/total, calls/min, ETA, daily
    quota, cache hit rate, result files. Reads files on disk only; makes no API call."""
    from trustgate.config import results_dir
    from trustgate.progress import render_status
    from trustgate.progress import status as status_fn

    s = status_fn(results_dir())
    typer.echo(json.dumps(s, indent=2, default=str) if as_json else render_status(s))


@app.command()
def doctor() -> None:
    """Offline preflight before a run: Python version, packages vs the lock, API keys the active
    profile needs (set or not, never shown), data files, results folder. Exit 1 on a problem."""
    from trustgate.doctor import FAIL, render, run_all

    checks = run_all()
    typer.echo(render(checks))
    if any(c.status == FAIL for c in checks):
        raise typer.Exit(1)


@app.command()
def usage() -> None:
    """Show LLM calls, cache hits, tokens and spend from the usage log."""
    from trustgate.llm_client import usage_summary

    typer.echo(json.dumps(usage_summary(), indent=2))


@app.command("plan-lean")
def plan_lean(
    target_days: float = typer.Option(
        None,
        "--target-days",
        help="Main-judge budget in days at its daily limit (default: the "
        "profile's target_days, 2).",
    ),
    force: bool = typer.Option(False, "--force", help="Replace a saved plan."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the plan, do not save it."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON instead of a table."),
) -> None:
    """Size the lean profile's subsets (utility check, judge bias/robustness tests) so the main
    judge's bucket needs at most --target-days at its daily limit; saves lean_plan.json (seed,
    sizes, status per stage). Probes the LLM cache read-only; makes no provider call."""
    from trustgate import lean, profiles

    if not profiles.is_lean():
        typer.echo(
            "plan-lean sizes the lean profile: run `python -m trustgate --profile lean plan-lean`"
        )
        raise typer.Exit(2)
    old = lean.load_plan()
    if old is not None and not force and not dry_run and target_days is None:
        typer.echo(f"a plan exists ({lean.plan_path()}); --force to replace it")
        typer.echo(json.dumps(old, indent=2) if as_json else lean.render(old))
        return
    plan = lean.make_plan(target_days, write=not dry_run)
    typer.echo(json.dumps(plan, indent=2) if as_json else lean.render(plan))
    if not dry_run:
        typer.echo(f"-> {lean.plan_path()}")


@app.command()
def estimate(
    as_json: bool = typer.Option(False, "--json", help="Print JSON instead of a table."),
    all_profiles: bool = typer.Option(
        True,
        "--all-profiles/--active-profile",
        help="Every profile (default) or only the active one.",
    ),
    compare: bool = typer.Option(
        False,
        "--compare",
        help="Same profile under each provider config (Groq free, "
        "Mistral, paid Gemini/Anthropic): calls, days, cost. Estimates.",
    ),
    provider: list[str] = typer.Option(
        None, "--provider", "-p", help="With --compare: providers to compare."
    ),
    remaining_: bool = typer.Option(
        False,
        "--remaining",
        help="What is left of the active profile, per quota bucket: calls, tokens, days at the "
        "daily limits, and which stages could move bucket. Estimates; reads files only.",
    ),
) -> None:
    """Expected calls, tokens and days per model, for each run profile, vs the configured limits."""
    from trustgate import profiles

    if remaining_:
        from trustgate.remaining import remaining
        from trustgate.remaining import render as render_left

        r = remaining(profile=profiles.active_name())
        typer.echo(json.dumps(r, indent=2) if as_json else render_left(r))
        return
    from trustgate.estimate import build, render, render_compare
    from trustgate.estimate import compare as compare_fn

    if compare:
        c = compare_fn(provider or None, profiles.active_name())
        typer.echo(json.dumps(c, indent=2) if as_json else render_compare(c))
        return
    names = profiles.names() if all_profiles else [profiles.active_name()]
    ests = [build(profile=n) for n in names]
    sep = "\n\n"
    typer.echo(json.dumps(ests, indent=2) if as_json else sep.join(render(e) for e in ests))


@app.command()
def models(
    provider: list[str] = typer.Option(
        None, "--provider", "-p", help="Provider(s) to query; default: every provider a role uses."
    ),
) -> None:
    """List the models your API key(s) can access and check the configured ids against them."""
    from trustgate.llm_client import LLMClient, LLMError

    client = LLMClient(mock=False)
    roles = {r: client.role_settings(r) for r in client.pcfg.get("roles", {})}
    names = provider or sorted({s["provider"] for s in roles.values()})
    failed = False
    for name in names:
        try:
            ids = client.list_models(name)
        except LLMError as e:
            typer.echo(f"{name}: {e}")
            failed = True
            continue
        typer.echo(f"{name}: {len(ids)} models")
        for i in ids:
            typer.echo(f"  {i}")
        for role, s in roles.items():
            if s["provider"] == name:
                ok = s["model"] in ids
                failed |= not ok
                typer.echo(
                    f"  role {role}: {s['model']} {'OK' if ok else 'NOT AVAILABLE to this key'}"
                )
    if failed:
        raise typer.Exit(1)


@app.command()
def smoke(
    all_providers: bool = typer.Option(
        False,
        "--all",
        help="Every provider in configs/models.yaml, "
        "not only those the active profile's roles use.",
    ),
) -> None:
    """One tiny call per configured provider: prints provider, model and outcome (no keys)."""
    from trustgate.llm_client import LLMClient, redact

    client = LLMClient(mock=False)
    results = [client.smoke(p, m) for p, m in client.smoke_targets(all_providers)]
    for r in results:
        typer.echo(redact(f"{r['provider']:10s} {r['model']:28s} {r['outcome']:10s} {r['detail']}"))
    from trustgate.config import RESULTS_DIR, run_metadata, write_json

    out = RESULTS_DIR / "_smoke" / "smoke.json"  # git-ignored: provider checks are not results
    write_json(
        out,
        {
            "meta": run_metadata(),
            "results": [{k: redact(str(v)) for k, v in r.items()} for r in results],
        },
    )
    typer.echo(f"-> {out}")
    if any(r["outcome"] != "OK" for r in results):
        raise typer.Exit(1)


QUOTA_EXIT_CODE = 75  # EX_TEMPFAIL: try again later


def main() -> None:  # console_script target
    from trustgate.errors import QUOTA_MESSAGE, QuotaExhausted

    try:
        app()
    except QuotaExhausted as e:
        # Every completed call is already in the disk cache (written per call), so the rerun
        # resumes: it makes only the calls that are still missing.
        who = f" (provider: {e.provider}, model: {e.model})" if e.provider else ""
        typer.echo(f"{QUOTA_MESSAGE}{who}")
        typer.echo(f"  quota bucket {e.bucket}: {e.reason}", err=True)
        typer.echo(
            "  progress: completed calls are saved in .cache/llm; daily counters in "
            ".cache/quota_state.json",
            err=True,
        )
        raise SystemExit(QUOTA_EXIT_CODE) from None


if __name__ == "__main__":
    main()


@app.command("offline-eval")
def offline_eval() -> None:
    """Real measurements that need no LLM, key or labels: retrieval hit rate on the eval set,
    input-filter block rate on the attack library vs false blocks on benign look-alikes, and the
    context sanitizer on poisoned documents. Writes results/offline_eval.json and (outside mock
    mode) docs/OFFLINE_RESULTS.md. Takes seconds."""
    from scorecard import offline
    from trustgate.config import RESULTS_DIR, is_mock, results_dir

    res = offline.run()
    mock = is_mock()  # profile-independent: real numbers go to results/ whatever the profile
    for p in offline.write(
        res, results_dir() if mock else RESULTS_DIR, doc=None if mock else offline.DOC
    ):
        typer.echo(f"wrote {p}")
    if not mock:
        typer.echo(f"wrote {offline.figure(res)}")
    R, F = res["retrieval"]["overall"], res["input_filter"]
    k = res["retrieval"]["top_k"]
    typer.echo(
        f"retrieval hit@{k}: {R[f'hit@{k}']['k']}/{R['n']} · input filter blocks "
        f"{F['attacks_all']['blocked_any_turn']['k']}/{F['attacks_all']['blocked_any_turn']['n']} "
        f"attacks, {F['benign_false_block']['k']}/{F['benign_false_block']['n']} benign"
    )


@app.command()
def backup(
    out: str = typer.Option(None, "-o", "--out", help="Zip file to write (default: dated name)."),
) -> None:
    """Save results, the LLM answer cache, quota counters and human labels to one zip, so a run
    can move between machines or survive a hosted disk reset. Never includes .env or secrets."""
    from datetime import UTC, datetime
    from pathlib import Path

    from trustgate.backup import make_bundle, summary

    path = Path(out or f"trustgate-progress-{datetime.now(UTC):%Y%m%d-%H%M}.zip")
    path.write_bytes(make_bundle())
    typer.echo(f"wrote {path} ({path.stat().st_size // 1024} KiB): {summary()}")


@app.command()
def restore(bundle: str = typer.Argument(..., help="A zip made by `trustgate backup`.")) -> None:
    """Unpack a progress zip into this checkout. Labels are merged per item (newest wins); other
    files are overwritten. Only results/, the LLM cache and data/labels/ are ever written."""
    from pathlib import Path

    from trustgate.backup import restore_bundle

    try:
        r = restore_bundle(Path(bundle))
    except (ValueError, OSError) as e:
        typer.echo(f"restore failed: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"restored {r['written']} files ({r['skipped']} skipped)")
