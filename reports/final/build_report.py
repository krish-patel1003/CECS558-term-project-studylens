"""Render reports/final/final_report.html to final_report.pdf with headless Chrome and check the page limit.

    python reports/final/build_report.py --video-url https://youtu.be/XXXX

Needs Playwright (pip install playwright) and an installed Chrome or Edge. Prints the page count and fails if
it exceeds 8. Without --video-url the PDF carries a visible placeholder.
"""

import argparse
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-url", default="VIDEO URL TO BE ADDED")
    ap.add_argument("--channel", default="chrome", help="chrome or msedge")
    ap.add_argument("--playwright-path", default="", help="extra sys.path entry where playwright is installed")
    a = ap.parse_args()
    if a.playwright_path:
        sys.path.insert(0, a.playwright_path)
    from playwright.sync_api import sync_playwright

    html = (HERE / "final_report.html").read_text(encoding="utf-8").replace("{{VIDEO_URL}}", a.video_url)
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=HERE, delete=False, encoding="utf-8") as f:
        f.write(html)
        tmp = Path(f.name)
    out = HERE / "final_report.pdf"
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(channel=a.channel, headless=True)
            page = b.new_page()
            page.goto(tmp.as_uri(), wait_until="networkidle")
            page.pdf(path=str(out), format="Letter", print_background=True, prefer_css_page_size=True)
            b.close()
    finally:
        tmp.unlink(missing_ok=True)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", out.read_bytes()))
    print(f"wrote {out} ({pages} pages)")
    if pages > LIMIT:
        sys.exit(f"over the {LIMIT}-page limit")


if __name__ == "__main__":
    main()
