import sys
from pathlib import Path
import fitz  # PyMuPDF
from bs4 import BeautifulSoup

for p in sorted(Path("data/raw").iterdir()):
    if p.suffix.lower() == ".pdf":
        doc = fitz.open(p)
        text = "".join(page.get_text() for page in doc)
        pages = len(doc)
    elif p.suffix.lower() in (".html", ".htm"):
        text = BeautifulSoup(p.read_text(errors="replace"), "html.parser").get_text(" ", strip=True)
        pages = "-"
    else:
        continue
    print(f"{p.name} | pages={pages} | chars={len(text)}")
    print("   ", " ".join(text.split())[:150], "\n")