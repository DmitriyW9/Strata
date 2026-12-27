"""#5484: the Monitor's recent-requests table shows the VRAM hit rate column only when a request has a hit rate. On a Mac
(unified memory) and for a model wholly in VRAM the engine reports none, and a column of dashes read as something
missing. The web page (serve/web/app.js, run in node with stand-ins) and the app's Monitor (app/host) both."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "serve" / "web"
NODE = shutil.which("node")


def requests_block(text: str) -> str:
    start = text.index("  // recent requests")
    return text[start:text.index('  const all = $("req-all");', start)]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class WebTable(unittest.TestCase):
    def render(self, requests, full_cache=None):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        cache = "".join(f"promptFullCache.set({json.dumps(k)}, {json.dumps(v)});\n"
                        for k, v in (full_cache or {}).items())
        script = ("const els = {}; const $ = (id) => (els[id] ||= {id, innerHTML: '', hidden: false});\n"
                  "const esc = (s) => String(s); const fmt = (n, d = 0) => (n == null ? '–' : Number(n).toFixed(d));\n"
                  "const requestTime = new Intl.DateTimeFormat(undefined, {hour:'2-digit', minute:'2-digit', second:'2-digit'}); let reqShowAll = false;\n"
                  "const promptFullCache = new Map(); let reqTableHtml = null;\n"
                  f"{cache}"
                  f"function run(requests) {{\n{requests_block(app)}\n}}\nrun({json.dumps(requests)});\n"
                  "console.log(JSON.stringify({hidden: $('req-hit').hidden, body: $('req-body').innerHTML}));")
        done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        return json.loads(done.stdout)

    def table(self, requests):
        out = self.render(requests)
        return out["hidden"], [len(re.findall(r"<td", row)) for row in out["body"].split("</tr>") if "<td" in row]

    def request_cells(self, requests, full_cache=None):
        out = self.render(requests, full_cache)
        return re.findall(r'<td class="request-preview"[^>]*>', out["body"])

    ROW = {"time": 1, "finish": "stop", "prompt_tokens": 200, "reused": 0, "output_tokens": 50, "prompt_ms": 100,
           "decode_tok_s": 80, "duration_s": 1.2}

    def test_a_mac_run_has_no_hit_rate_column(self):
        hidden, cells = self.table([dict(self.ROW, hit_rate=None), dict(self.ROW)])
        self.assertTrue(hidden)
        self.assertEqual(cells, [9, 9])          # time, status, request, prompt, reused, output, prefill, decode, duration

    def test_one_request_with_a_hit_rate_shows_the_column_for_all(self):
        hidden, cells = self.table([dict(self.ROW, hit_rate=0.91, pcie_share=0.05), dict(self.ROW, hit_rate=None)])
        self.assertFalse(hidden)
        self.assertEqual(cells, [10, 10])

    def test_the_empty_table_spans_the_columns_shown(self):
        hidden, _ = self.table([])
        self.assertTrue(hidden)
        app = (WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn('colspan="${anyHit ? 10 : 9}"', requests_block(app))

    def test_the_header_cell_is_the_one_the_page_hides(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        self.assertRegex(html, r'<th class="num" id="req-hit"[^>]*>VRAM hit rate</th>')

    # The Request column's tooltip carries the whole processed request, with no character limit. /metrics sends
    # only the 20-character preview, so a truncated cell is marked for a lazy GET /api/preview?id= on hover.
    def test_an_untruncated_preview_is_its_own_tooltip(self):
        cell, = self.request_cells([dict(self.ROW, prompt_preview="a short ask", prompt_preview_truncated=False)])
        self.assertIn('title="a short ask"', cell)
        self.assertNotIn("data-req-id", cell)

    def test_a_truncated_cell_waits_for_the_full_text(self):
        cell, = self.request_cells([dict(self.ROW, id="abc123", prompt_preview="x" * 20, prompt_preview_truncated=True)])
        self.assertNotIn("title=", cell)
        self.assertIn('data-req-id="abc123"', cell)     # the page fetches api/preview?id=abc123 on hover

    def test_a_truncated_cell_shows_the_whole_text_once_known(self):
        whole = "a prompt far past twenty characters, and it keeps going: " + "tail " * 40
        row = dict(self.ROW, id="abc123", prompt_preview=whole[:20], prompt_preview_truncated=True)
        cell, = self.request_cells([row], full_cache={"abc123": whole})
        self.assertIn(f'title="{whole}"', cell)         # no cut: the tooltip is unbounded
        self.assertNotIn("data-req-id", cell)

    def test_a_dropped_row_stays_marked_but_a_gone_one_is_not_fetched_again(self):
        # the cache says the server no longer retains the text (null): the hover listener skips it (see app.js)
        app = (WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn("cached === null", app)           # null = not retained: no repeated fetch


class AppTable(unittest.TestCase):
    def test_the_app_monitor_shows_the_column_only_with_a_reading(self):
        src = (ROOT.parent / "app" / "host" / "src" / "screens" / "Monitor.tsx").read_text(encoding="utf-8")
        self.assertIn("const anyHit = requests.some(r => hasReading(r.hitRate));", src)
        self.assertRegex(src, r'\{tr\(anyHit \? <th className="num"[^>]*>\{tr\("VRAM hit rate"\)\}</th> : null\)\}')
        self.assertRegex(src, r"\{tr\(anyHit \? <td className=\"num\">\{tr\(hasReading\(r\.hitRate\)")
        self.assertIn("colSpan={(multipleModels ? 9 : 8) - (anyHit ? 0 : 1)}", src)


if __name__ == "__main__":
    unittest.main()
