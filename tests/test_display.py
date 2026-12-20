"""Dollar signs must survive Streamlit markdown (which reads "$...$" as LaTeX); saved labels
must stay exactly as entered."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from trustgate.display import md_escape

BS = "\\"


@pytest.mark.parametrize(
    "raw, shown",
    [
        (
            "fee of $30 per item ... maximum daily charge is therefore $90",
            f"fee of {BS}$30 per item ... maximum daily charge is therefore {BS}$90",
        ),
        ("$5", f"{BS}$5"),
        ("$$", f"{BS}${BS}$"),
        ("no money here", "no money here"),
        ("", ""),
        (None, ""),
        (30, "30"),
        (f"already {BS}$5", f"already {BS}$5"),  # escaped: left alone
        (f"path C:{BS}{BS}$x", f"path C:{BS}{BS}{BS}$x"),  # escaped backslash, then a bare $
    ],
)
def test_md_escape(raw, shown):
    assert md_escape(raw) == shown


def test_md_escape_is_idempotent_and_keeps_text():
    text = "Overdraft $30, max $90/day; APR 24.99% [NWB-02#1]"
    once = md_escape(text)
    assert md_escape(once) == once
    assert once.replace(BS + "$", "$") == text  # only the escapes were added


def test_saved_labels_are_not_escaped(_isolated_labels):
    from judge import labeling
    from judge.judge import dimensions

    note = "says fee is $30 but cap is $90"
    labeling.write_label("r", "FAC-007", {d: 3 for d in dimensions()}, note)
    saved = labeling.read_labels("r")["FAC-007"]
    assert saved["notes"] == note
    assert BS not in (_isolated_labels / "r.jsonl").read_text(encoding="utf-8")


def _markdown_calls(path: Path) -> list[ast.Call]:
    """Streamlit calls that render markdown with non-literal text."""
    md_funcs = {"markdown", "info", "caption", "error", "warning", "success", "subheader", "title"}
    calls = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in md_funcs
            and node.args
            and not isinstance(node.args[0], ast.Constant)
        ):
            calls.append(node)
    return calls


@pytest.mark.parametrize(
    "page",
    [
        "judge/label_app.py",
        "judge/label_ui.py",
        "dashboard/app.py",
        "dashboard/live_demo.py",
        "dashboard/label_page.py",
    ],
)
def test_streamlit_pages_escape_dynamic_markdown(page):
    """Every markdown call with dynamic text routes each interpolated value through esc()."""
    root = Path(__file__).resolve().parents[1]
    unescaped = []
    for call in _markdown_calls(root / page):
        arg = call.args[0]
        if isinstance(arg, ast.Call) and getattr(arg.func, "id", "") == "esc":
            continue
        if isinstance(arg, ast.JoinedStr):
            for v in arg.values:
                if isinstance(v, ast.FormattedValue):
                    inner = v.value
                    ok = (
                        (isinstance(inner, ast.Call) and getattr(inner.func, "id", "") == "esc")
                        or isinstance(inner, ast.Call)
                        and getattr(inner.func, "id", "") == "len"
                        or (isinstance(inner, ast.Subscript) and "chunk_id" in ast.unparse(inner))
                    )  # in `code`
                    if not ok:
                        unescaped.append(f"line {call.lineno}: {ast.unparse(v.value)}")
            continue
        unescaped.append(f"line {call.lineno}: {ast.unparse(arg)}")
    assert not unescaped, f"{page}: markdown text not escaped: {unescaped}"


def test_fee_with_two_dollar_amounts_renders_literally():
    from trustgate.display import md_escape

    shown = md_escape("fee is $5 and $10")
    assert shown == "fee is \\$5 and \\$10"  # no unescaped $ pair left for LaTeX
    assert shown.replace("\\$", "").count("$") == 0
