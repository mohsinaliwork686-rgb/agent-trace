"""The self-contained viewer page that ``agent-trace html`` writes.

The viewer's stylesheet and scripts are inlined, and the trace file goes in a JSON script tag, so
the page opens from disk with no server and no network. Everything ``<`` in the data is written as
``\\u003c``, so a span named ``</script>`` can't end the tag early.
"""

from __future__ import annotations

import html
import json
from importlib.resources import files

VIEWER = files("agent_trace").joinpath("viewer")
DATA_MARKER = "<!-- agent-trace:data -->"


def _asset(name: str) -> str:
    return VIEWER.joinpath(name).read_text(encoding="utf-8")


def render(text: str, title: str = "trace") -> str:
    page = _asset("index.html")
    data = json.dumps({"name": title, "text": text}, ensure_ascii=False).replace("<", "\\u003c")
    replacements = {
        '<link rel="stylesheet" href="style.css">': f"<style>\n{_asset('style.css')}</style>",
        '<script src="model.js"></script>': f"<script>\n{_asset('model.js')}</script>",
        '<script src="app.js"></script>': f"<script>\n{_asset('app.js')}</script>",
        DATA_MARKER: f'<script type="application/json" id="trace-data">{data}</script>',
        "<title>agent-trace viewer</title>": f"<title>{html.escape(title)} · agent-trace</title>",
    }
    for old, new in replacements.items():
        if old not in page:
            raise RuntimeError(f"the viewer page has no {old!r} to replace")
        page = page.replace(old, new)
    return page
