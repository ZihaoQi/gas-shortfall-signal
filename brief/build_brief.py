"""Render the two-page brief to PDF with a headless Chromium browser (Chrome, Brave, Edge or Chromium).

    .venv/bin/python brief/make_figures.py
    .venv/bin/python brief/build_brief.py <github-username>

Writes brief/gas-shortfall-signal-brief.pdf.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_NAME = "gas-shortfall-signal"
BROWSERS = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "google-chrome", "chromium", "chromium-browser"]


def browser():
    for b in [os.environ.get("CHROME")] + BROWSERS:
        if b and (Path(b).exists() or shutil.which(b)):
            return b
    sys.exit("No Chromium-based browser found; set CHROME=/path/to/browser")


def svg(name):
    s = (HERE / f"{name}.svg").read_text()
    s = re.sub(r"<\?xml.*?\?>|<!DOCTYPE.*?>", "", s, flags=re.S)
    return re.sub(r'(<svg[^>]*?) width="[^"]*" height="[^"]*"', r"\1", s, count=1)


def main(user):
    repo, pages = f"https://github.com/{user}/{REPO_NAME}", f"https://{user.lower()}.github.io/{REPO_NAME}/"
    html = (HERE / "brief.html").read_text()
    for k, v in {"{{REPO}}": repo, "{{REPO_SHORT}}": repo.removeprefix("https://"), "{{PAGES}}": pages,
                 "{{PAGES_SHORT}}": pages.removeprefix("https://").rstrip("/"),
                 "{{FIG_GAS}}": svg("gas_share"), "{{FIG_UK}}": svg("uk_quintiles")}.items():
        html = html.replace(k, v)
    tmp = HERE / "_rendered.html"
    tmp.write_text(html)
    out = HERE / f"{REPO_NAME}-brief.pdf"
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", tmp.as_uri()], check=True, capture_output=True, timeout=120)
    tmp.unlink()
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "YOUR-USERNAME")
