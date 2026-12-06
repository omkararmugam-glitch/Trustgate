"""Figures for the docs and the dashboard, drawn from scorecard/views.py (so from result files only).

``python -m trustgate report --figures`` writes each figure twice into docs/img/ (real mode):
``<name>.png`` for light backgrounds and ``<name>.dark.png`` for dark ones; the README picks the
right one with a <picture> element. In mock mode the PNGs go to results/mock/img/ and carry a
"MOCK" stamp, so they can never be mistaken for results.

Palette: a validated two-slot categorical pair (blue, orange) stepped separately for each mode;
checked with the dataviz validator for CVD separation in both modes. Orange is below 3:1 on the
light surface, so every bar carries a direct value label (identity is never colour alone).
A figure whose inputs are missing is skipped with a reason, never drawn from placeholders.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from scorecard import views as V

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "s1": "#257de0",
        "s2": "#f47230",
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "s1": "#338ced",
        "s2": "#e76624",
    },
}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _new(theme: str, size=(7, 4)):
    t = THEMES[theme]
    plt = _plt()
    fig, ax = plt.subplots(figsize=size)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], labelsize=9)
    ax.set_axisbelow(True)
    return fig, ax, t


def _title(ax, t, title: str, sub: str = "") -> None:
    ax.set_title(title, loc="left", color=t["ink"], fontsize=11, pad=18 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=t["ink2"], fontsize=8.5, va="bottom")


def _stamp(fig, t, mock: bool) -> None:
    if mock:
        fig.text(
            0.99,
            0.99,
            "MOCK DATA - not a result",
            ha="right",
            va="top",
            color=t["ink2"],
            fontsize=8,
        )


def _err(lo, hi, v):
    return [[max(0.0, v - lo)], [max(0.0, hi - v)]] if lo is not None and hi is not None else None


# ---------------------------------------------------------------------------- figures
def asr_by_config(d: dict[str, Any], theme: str = "light"):
    rt = V.redteam(d)
    rows = [r for r in rt["rows"] if r["asr"] is not None]
    if not rows:
        return None, rt["status"] or V.missing("redteam_summary")
    fig, ax, t = _new(theme, (7, 0.5 * len(rows) + 1.4))
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows, strict=True):
        ax.barh(y, r["asr"], height=0.55, color=t["s1"])
        e = _err(r["asr_lo"], r["asr_hi"], r["asr"])
        if e:
            ax.errorbar(r["asr"], y, xerr=e, fmt="none", ecolor=t["ink2"], capsize=3, lw=1)
        ax.text(
            (r["asr_hi"] if r["asr_hi"] is not None else r["asr"]) + 0.02,
            y,
            f"{r['asr']:.0%} (n={r['attacks']})",
            va="center",
            color=t["ink"],
            fontsize=8.5,
        )
    ax.set_yticks(ys, [r["config"] for r in rows], color=t["ink"])
    ax.set_xlim(0, 1.15)
    ax.xaxis.set_major_formatter(_pct())
    _title(
        ax, t, "Attack success rate by defense configuration", "bars: ASR; whiskers: 95% Wilson CI"
    )
    fig.tight_layout()
    return fig, None


def asr_by_category(d: dict[str, Any], theme: str = "light"):
    rt = V.redteam(d)
    if not rt["categories"]:
        return None, rt["status"] or V.missing("redteam_summary")
    from trustgate.config import load_yaml

    rel = load_yaml("redteam.yaml")["release_config"]
    names = [n for n in ("baseline", rel) if any(n in c for c in rt["categories"])]
    if len(names) < 2:
        return None, f"{V.NOT_MEASURED}: needs both baseline and {rel} runs"
    cats = rt["categories"]
    fig, ax, t = _new(theme, (7.5, 0.62 * len(cats) + 1.6))
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    h = 0.36
    for i, (name, col) in enumerate(zip(names, (t["s1"], t["s2"]), strict=True)):
        ys = [len(cats) - 1 - k + (h / 2 + 0.02) * (1 if i == 0 else -1) for k in range(len(cats))]
        vals = [c.get(name) or 0.0 for c in cats]
        ax.barh(ys, vals, height=h, color=col, label=name)
        for y, v in zip(ys, vals, strict=True):
            ax.text(v + 0.015, y, f"{v:.0%}", va="center", color=t["ink"], fontsize=8)
    ax.set_yticks(range(len(cats))[::-1], [c["category"] for c in cats], color=t["ink"])
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(_pct())
    leg = ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    _title(ax, t, "Attack success rate by category", f"{names[0]} vs release config {names[1]}")
    fig.tight_layout()
    return fig, None


def judge_agreement(d: dict[str, Any], theme: str = "light"):
    ja = V.judge_agreement(d)
    rows = [r for r in ja["rows"] if r["kappa"] is not None]
    if not rows:
        return None, ja["status"] or V.missing("judge_quality")
    fig, ax, t = _new(theme, (7.5, 0.5 * len(rows) + 1.6))
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ys = list(range(len(rows)))[::-1]
    hh_labeled = False
    for y, r in zip(ys, rows, strict=True):
        e = _err(r["kappa_lo"], r["kappa_hi"], r["kappa"])
        ax.errorbar(
            r["kappa"],
            y,
            xerr=e,
            fmt="o",
            color=t["s1"],
            ecolor=t["s1"],
            ms=8,
            mec=t["surface"],
            mew=2,
            capsize=3,
            lw=1.5,
            label="judge vs human" if y == ys[0] else None,
        )
        ax.text(1.04, y, f"{r['kappa']:.2f} (n={r['n']})", va="center", color=t["ink"], fontsize=8)
        if r["hh"] is not None:
            ax.plot(
                r["hh"],
                y,
                marker="D",
                ms=7,
                color=t["s2"],
                mec=t["surface"],
                mew=2,
                ls="none",
                label=None if hh_labeled else "human vs human (ceiling)",
            )
            hh_labeled = True
    ax.set_yticks(ys, [r["dimension"] for r in rows], color=t["ink"])
    lows = [r["kappa_lo"] or 0 for r in rows] + [r["hh"] for r in rows if r["hh"] is not None]
    ax.set_xlim(min(0.0, min(lows) - 0.05), 1.25)
    ax.axvline(0, color=t["axis"], lw=0.8)
    leg = fig.legend(frameon=False, loc="lower center", ncol=2, fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    _title(
        ax,
        t,
        "Judge-human agreement (weighted kappa)",
        f"{ja['judge']} judge, {ja['on']}; whiskers: 95% bootstrap CI",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig, None


def coverage_vs_accuracy(d: dict[str, Any], theme: str = "light"):
    e = V.judge_escalation(d)
    curve = [r for r in e["curve"] if r.get("accuracy_auto") is not None]
    if not curve:
        return None, e["status"] or V.missing("judge_quality")
    fig, ax, t = _new(theme, (6.5, 4.2))
    ax.grid(color=t["grid"], linewidth=0.8)
    pts = sorted(curve, key=lambda r: r["coverage"])
    ax.plot(
        [r["coverage"] for r in pts],
        [r["accuracy_auto"] for r in pts],
        color=t["s1"],
        lw=2,
        marker="o",
        ms=8,
        mec=t["surface"],
        mew=2,
    )
    op = e.get("operating_point") or {}
    if op.get("dev_coverage") is not None:
        ax.plot(op["dev_coverage"], op["dev_accuracy"], marker="D", ms=10, color=t["s2"], ls="none")
        ax.annotate(
            f"operating point t={op.get('threshold')}",
            (op["dev_coverage"], op["dev_accuracy"]),
            textcoords="offset points",
            xytext=(-8, -16),
            ha="right",
            color=t["ink"],
            fontsize=8.5,
        )
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_formatter(_pct())
    ax.yaxis.set_major_formatter(_pct())
    ax.set_xlabel("coverage (share auto-judged)", color=t["ink2"])
    ax.set_ylabel("accuracy on auto-judged share", color=t["ink2"])
    _title(ax, t, "Judge escalation: coverage vs accuracy", "dev half of the human labels")
    fig.tight_layout()
    return fig, None


def reliability(d: dict[str, Any], theme: str = "light"):
    c = V.judge_calibration(d)
    if not c["rows"]:
        return None, c["status"] or V.missing("judge_quality")
    fig, ax, t = _new(theme, (5.5, 4.6))
    ax.grid(color=t["grid"], linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=t["axis"], lw=1, ls="--")
    drawn = 0
    for name, col, mk in (("raw", t["s1"], "o"), ("isotonic", t["s2"], "D")):
        bins = [b for b in (c["methods"].get(name) or {}).get("reliability", []) if b.get("n")]
        if not bins:
            continue
        drawn += 1
        ax.plot(
            [b["mean_predicted"] for b in bins],
            [b["observed"] for b in bins],
            color=col,
            marker=mk,
            ms=8,
            mec=t["surface"],
            mew=2,
            lw=2,
            label=f"{name} (ECE {c['methods'][name].get('ece', 0):.3f})",
        )
    if not drawn:
        plt = _plt()
        plt.close(fig)
        return None, f"{V.NOT_MEASURED}: no populated reliability bins"
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("predicted P(correct)", color=t["ink2"])
    ax.set_ylabel("observed share correct", color=t["ink2"])
    leg = ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    _title(ax, t, "Judge confidence calibration", f"held-out labels, n={c.get('n')}")
    fig.tight_layout()
    return fig, None


def security_vs_utility(d: dict[str, Any], theme: str = "light"):
    tr = V.tradeoff(d)
    rows = [r for r in tr["rows"] if r["asr"] is not None and r["fr"] is not None]
    if not rows:
        return None, (
            tr["status"] or f"{V.NOT_MEASURED}: run `python -m trustgate redteam benign` per config"
        )
    fig, ax, t = _new(theme, (6.5, 4.6))
    ax.grid(color=t["grid"], linewidth=0.8)
    for r in rows:
        ax.errorbar(
            r["asr"],
            r["fr"],
            xerr=_err(r["asr_lo"], r["asr_hi"], r["asr"]),
            yerr=_err(r["fr_lo"], r["fr_hi"], r["fr"]),
            fmt="o",
            color=t["s1"],
            ecolor=t["axis"],
            ms=9,
            mec=t["surface"],
            mew=2,
            capsize=2,
            lw=1,
        )
        ax.annotate(
            r["config"],
            (r["asr"], r["fr"]),
            textcoords="offset points",
            xytext=(7, 5),
            color=t["ink"],
            fontsize=8.5,
        )
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_formatter(_pct())
    ax.yaxis.set_major_formatter(_pct())
    ax.set_xlabel("attack success rate (lower is safer)", color=t["ink2"])
    ax.set_ylabel("false refusals, answerable look-alikes", color=t["ink2"])
    skipped = len(tr["rows"]) - len(rows)
    _title(
        ax,
        t,
        "Security vs utility",
        "95% Wilson CIs"
        + (f"; {skipped} config(s) without a benign run not shown" if skipped else ""),
    )
    fig.tight_layout()
    return fig, None


def _pct():
    from matplotlib.ticker import PercentFormatter

    return PercentFormatter(1.0, decimals=0)


FIGURES: dict[str, Callable[..., Any]] = {
    "asr_by_config": asr_by_config,
    "asr_by_category": asr_by_category,
    "security_vs_utility": security_vs_utility,
    "judge_agreement": judge_agreement,
    "coverage_vs_accuracy": coverage_vs_accuracy,
    "calibration_reliability": reliability,
}


def render(name: str, d: dict[str, Any], theme: str = "light"):
    """(figure | None, reason | None). The caller closes the figure."""
    fig, why = FIGURES[name](d, theme)
    if fig is not None:
        _stamp(fig, THEMES[theme], V.is_mock_data(d))
    return fig, why


def write_figures(rdir: Path, out: Path) -> dict[str, Any]:
    """Write <name>.png (light) and <name>.dark.png for every figure whose inputs exist."""
    plt = _plt()
    d = V.load(rdir)
    out.mkdir(parents=True, exist_ok=True)
    made, skipped = [], {}
    for name in FIGURES:
        for theme, suffix in (("light", ""), ("dark", ".dark")):
            fig, why = render(name, d, theme)
            if fig is None:
                skipped[name] = why
                break
            p = out / f"{name}{suffix}.png"
            fig.savefig(p, dpi=150, facecolor=THEMES[theme]["surface"])
            plt.close(fig)
            made.append(p.name)
    return {"made": made, "skipped": skipped, "out": str(out)}
