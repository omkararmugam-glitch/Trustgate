"""``python -m trustgate labels stats``: label counts, completion and human-human agreement.

Reads only the label store and the assistant outputs (for the sample). Never judge outputs."""

from __future__ import annotations

from typing import Any

from judge import labels_store as store


def _items() -> list[dict[str, Any]]:
    from trustgate import evalset
    from trustgate.config import read_jsonl, results_dir

    path = results_dir() / "target_outputs.jsonl"
    return read_jsonl(path) if path.exists() else evalset.load()


def stats(n_boot: int | None = None, seed: int | None = None) -> dict[str, Any]:
    from judge.labeling import label_items
    from trustgate.config import load_yaml

    cfg = store.labeling_cfg()
    boot = load_yaml("judge.yaml").get("bootstrap", {})
    n_boot = n_boot or int(boot.get("n_boot", 2000))
    seed = int(boot.get("seed", 0)) if seed is None else seed
    outputs = _items()
    sample = label_items(outputs)
    overlap = label_items(outputs, overlap_only=True)
    sample_ids = {r["id"] for r in sample}
    overlap_ids = [r["id"] for r in overlap]
    primary = cfg.get("primary_rater") or "me"
    second = cfg.get("second_rater") or "second"
    raters = {}
    for r in store.list_raters():
        rows = store.read(r)
        target = overlap_ids if r == second else sorted(sample_ids)
        n_done = sum(1 for i in target if i in rows)
        raters[r] = {
            "labels": len(rows),
            "target": len(target),
            "target_set": "overlap" if r == second else "labeling sample",
            "done_in_target": n_done,
            "completion": n_done / len(target) if target else None,
            "unsure": sum(1 for v in rows.values() if v.get("unsure")),
            "outside_sample": sum(1 for i in rows if i not in sample_ids),
            "last_saved": max((v.get("timestamp", "") for v in rows.values()), default=None),
        }
    out: dict[str, Any] = {
        "sample_size": len(sample),
        "overlap_size": len(overlap_ids),
        "primary_rater": primary,
        "second_rater": second,
        "raters": raters,
    }
    if primary in raters and second in raters:
        hh = store.human_human_stats(primary, second, overlap_ids, n_boot=n_boot, seed=seed)
        out["human_human"] = (
            hh if hh.get("n") else {"status": "human-human agreement: not measured"}
        )
    else:
        out["human_human"] = {
            "status": "human-human agreement: not measured "
            f"(needs labels from both '{primary}' and '{second}')"
        }
    return out


def _f(v: Any) -> str:
    return "n/a" if v is None or v != v else f"{v:.2f}"


def render(s: dict[str, Any]) -> str:
    lines = [f"labeling sample: {s['sample_size']} items; overlap: {s['overlap_size']} items"]
    if not s["raters"]:
        lines.append("no labels yet (python -m trustgate label --rater me)")
    for r, v in s["raters"].items():
        pct = "n/a" if v["completion"] is None else f"{v['completion']:.0%}"
        lines.append(
            f"  {r:10s} {v['done_in_target']}/{v['target']} of the {v['target_set']} ({pct}); "
            f"{v['unsure']} unsure; {v['labels']} labels in total; last saved {v['last_saved']}"
        )
    hh = s["human_human"]
    if "by_dimension" not in hh:
        lines.append(hh["status"])
    else:
        lines.append(f"human-human agreement on {hh['n']} overlap items ({hh['metric']}):")
        for d, m in hh["by_dimension"].items():
            lines.append(
                f"  {d:24s} kappa {_f(m['estimate'])}  95% CI [{_f(m['ci_low'])}, {_f(m['ci_high'])}]  n={m['n']}"
            )
    return "\n".join(lines)
