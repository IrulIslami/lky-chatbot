import csv, json, re
from pathlib import Path
import pymupdf
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

RAW = Path("data/raw")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

QUOTES = {0x201f: "'", 0x2018: "'", 0x2019: "'", 0x201c: '"', 0x201d: '"'}
HEADER = r"Singapore Government Press Release\s+Media Relations Division.{0,250}?Tel:\s*[\d\- ]+"

def read(path):
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".pdf":
        return "".join(page.get_text() for page in pymupdf.open(path))
    # give BeautifulSoup the raw bytes so it detects the file's real encoding
    return BeautifulSoup(path.read_bytes(), "html.parser").get_text(" ", strip=True)

chunks = []
for row in csv.DictReader(open("data/manifest.csv")):
    raw = read(RAW / row["filename"])

    if row["kind"] == "reference":
        # fact sheet: one line = one chunk, so each fact can be matched on its own
        pieces = [" ".join(line.split()) for line in raw.splitlines() if line.strip()]
    else:
        text = " ".join(raw.split())                                              # tidy whitespace
        text = re.sub(r"\b\d+\s+lky[\\/]\d{4}[\\/]\w+\.doc\b", " ", text, flags=re.I)  # page headers
        text = re.sub(HEADER, " ", text, flags=re.I | re.S)                       # press-release header
        text = text.translate(QUOTES)                                             # normalise quote marks
        pieces = splitter.split_text(text)

    for i, piece in enumerate(pieces):
        chunks.append({**row, "chunk_id": f'{row["filename"]}#{i}', "text": piece})
    print(row["filename"], "->", len(pieces), "chunks")

Path("data/chunks.json").write_text(json.dumps(chunks, indent=1))
print("TOTAL:", len(chunks))