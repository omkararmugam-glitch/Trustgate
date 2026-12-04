"""Helpers for showing stored text in Streamlit without changing what it says.

Streamlit markdown (``st.markdown``, ``st.info``, ``st.caption``, widget labels and help text)
treats text between two ``$`` signs as LaTeX: "a fee of $30 ... capped at $90" renders as math
with the dollar signs gone. ``md_escape`` escapes them for display only; the stored text
(eval items, answers, saved labels) is never modified.
"""

from __future__ import annotations

import re
from typing import Any

_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)((?:\\\\)*)\$")


def md_escape(text: Any) -> str:
    """``text`` with every ``$`` escaped as ``\\$`` so Streamlit markdown shows it literally.

    Idempotent: a ``$`` already escaped (odd number of backslashes before it) is left alone.
    ``None`` becomes ``""``.
    """
    if text is None:
        return ""
    return _UNESCAPED_DOLLAR.sub(lambda m: m.group(1) + "\\$", str(text))
