"""Build the pitch deck from reports/final/slides.html.

    python reports/final/build_slides.py [--playwright-path DIR] [--pymupdf-path DIR] [--pptx-path DIR]

Writes, next to this script:
  slides.pdf        Chrome render of slides.html (one 16:9 page per slide)
  slides.pptx       one full-slide picture per slide, with the speaker script in the notes (python-pptx)
  video_script.md   the speaker script with the time budget per slide

Needs Playwright + an installed Chrome, PyMuPDF and python-pptx. Text is edited in slides.html, then rebuilt.
"""

import argparse
import html
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIMIT_S = 10 * 60


def _sections(src: str) -> list[str]:
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)  # the header comment mentions <section> and <aside> too
    return re.findall(r'<section class="slide[^"]*">(.*?)</section>', src, flags=re.S)


def notes_of(src: str) -> list[str]:
    out = []
    for s in _sections(src):
        m = re.search(r'<aside class="notes">(.*?)</aside>', s, flags=re.S)
        if not m:
            out.append("")
            continue
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in m.group(1).splitlines()]  # keep line breaks (demo steps)
        out.append(html.unescape("\n".join(ln for ln in lines if ln)))
    return out


def titles_of(src: str) -> list[str]:
    secs = _sections(src)
    return [html.unescape(re.sub(r"<[^>]+>", "", (re.search(r"<h1[^>]*>(.*?)</h1>", s, flags=re.S) or [None, ""])[1])).strip() for s in secs]


def demo_set_section() -> list[str]:
    """The demo set (data/demo_set/manifest.json): per image, the suggestion chips and the one question
    left out of them to type on camera, with the expected answers."""
    import json
    path = HERE.parent.parent / "data" / "demo_set" / "manifest.json"
    if not path.exists():
        return []
    out = ["---", "", "# Demo set: questions per image", "",
           "Pick an image under *Demo set (real figures)* in the sample menu. The **chips** appear as suggestions;",
           "the **type yourself** question is left out of the chips so you can type it on camera.",
           "Expected answers follow the arrows as drawn in each figure.", ""]
    for i, d in enumerate(json.loads(path.read_text(encoding="utf-8"))["diagrams"], 1):
        t = d["type_yourself"]
        out += [f"## D{i}. {d['title'].removeprefix('Demo · ')}", "",
                f"`data/demo_set/{d['file']}` · expected quiz style: {d['expected_type']}", "",
                f"*Extraction:* {d['extraction']}", "",
                f"**Type yourself:** “{t['q']}”  ", f"Expected: {t['a']}", "",
                "| Chip | Expected answer |", "|---|---|"]
        out += [f"| {c['q']} | {c['a']} |" for c in d["chips"]] + [""]
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("playwright", "pymupdf", "pptx"):
        ap.add_argument(f"--{k}-path", default="")
    a = ap.parse_args()
    for p in (a.playwright_path, a.pymupdf_path, a.pptx_path):
        if p:
            sys.path.insert(0, p)
    from playwright.sync_api import sync_playwright
    import pymupdf
    from pptx import Presentation
    from pptx.util import Inches

    src = (HERE / "slides.html").read_text(encoding="utf-8")
    notes, titles = notes_of(src), titles_of(src)

    pdf = HERE / "slides.pdf"
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        page = b.new_page()
        page.goto((HERE / "slides.html").as_uri(), wait_until="networkidle")
        page.pdf(path=str(pdf), prefer_css_page_size=True, print_background=True)
        b.close()

    doc = pymupdf.open(pdf)
    assert doc.page_count == len(notes), (doc.page_count, len(notes))
    imgdir = HERE / "_slide_png"
    imgdir.mkdir(exist_ok=True)
    pres = Presentation()
    pres.slide_width, pres.slide_height = Inches(13.333), Inches(7.5)
    blank = pres.slide_layouts[6]
    for i, pg in enumerate(doc):
        png = imgdir / f"slide_{i + 1:02d}.png"
        pg.get_pixmap(dpi=200).save(png)
        s = pres.slides.add_slide(blank)
        pic = s.shapes.add_picture(str(png), 0, 0, width=pres.slide_width, height=pres.slide_height)
        pic.name = f"Slide {i + 1}: {titles[i]}"
        pic._element.nvPicPr.cNvPr.set("descr", titles[i])  # alt text
        s.notes_slide.notes_text_frame.text = notes[i]
    pres.save(HERE / "slides.pptx")

    total, lines = 0, ["# Pitch video script", "",
                       "Generated from the speaker notes in `slides.html` (`build_slides.py`). Times are the budget per segment;",
                       "the hard limit is 10:00. The demo is recorded separately and spliced in after slide 5.", ""]
    for i, (t, n) in enumerate(zip(titles, notes)):
        m = re.match(r"\[(\d+):(\d\d)\]\s*", n)
        sec = int(m.group(1)) * 60 + int(m.group(2)) if m else 0
        total += sec
        body = (n[m.end():] if m else n).replace("\n", "\n\n")  # one paragraph per line in Markdown
        lines += [f"## {i + 1}. {t}  ({m.group(1)}:{m.group(2)})" if m else f"## {i + 1}. {t}", "", body, ""]
    lines.insert(4, f"**Total budget: {total // 60}:{total % 60:02d}** (spec target 9:30, leaving a 30 s margin).\n")
    lines += demo_set_section()
    (HERE / "video_script.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote slides.pdf, slides.pptx ({doc.page_count} slides), video_script.md (budget {total // 60}:{total % 60:02d})")
    if total > LIMIT_S:
        sys.exit("script budget is over 10:00")


if __name__ == "__main__":
    main()
