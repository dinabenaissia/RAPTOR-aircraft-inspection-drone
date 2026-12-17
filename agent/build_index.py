"""Build the RAG index from the FAA manual (run once, ~1-3 minutes).
Keeps only the chapters you choose (default 4, 5, 6) and remembers each chunk's printed page."""
import argparse, json, os
import numpy as np
from rag import (ROOT, INDEX_JSON, INDEX_NPY, MANUAL, PAGE_RE, get_client, embed, page_label, chunk)

ap = argparse.ArgumentParser()
ap.add_argument("--pdf", default=os.path.join(ROOT, "docs", "AC_43.13-1B.pdf"))
ap.add_argument("--chapters", type=int, nargs="+", default=[4, 5, 6])
ap.add_argument("--pdf_pages", default=None,
                help="fallback, e.g. 150-320: use these PDF pages if printed page numbers can't be read")
ap.add_argument("--dry_run", action="store_true", help="only show what would be indexed")
ap.add_argument("--batch", type=int, default=20, help="chunks per Gemini request")
ap.add_argument("--pause", type=float, default=20, help="seconds between requests (free tier)")
a = ap.parse_args()

def read_pages(path):
    """Yield (page number, text). Uses pypdfium2 (Chrome's PDF engine, very tolerant);
    falls back to pypdf if pypdfium2 isn't installed."""
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(path)
        print(f"{MANUAL}: {len(pdf)} PDF pages (read with pypdfium2)")
        for i in range(len(pdf)):
            tp = pdf[i].get_textpage()
            yield i + 1, tp.get_text_range() or ""
    except ImportError:
        from pypdf import PdfReader
        reader = PdfReader(path)
        print(f"{MANUAL}: {len(reader.pages)} PDF pages (read with pypdf)")
        for i, page in enumerate(reader.pages, start=1):
            yield i, page.extract_text() or ""

chunks = []
lo, hi = map(int, a.pdf_pages.split("-")) if a.pdf_pages else (None, None)
skipped_toc = 0
for i, text in read_pages(a.pdf):
    if len(PAGE_RE.findall(text)) > 3:        # a contents/index page lists many page numbers: skip it
        skipped_toc += 1
        continue
    ch, label = page_label(text)
    if lo:
        if not (lo <= i <= hi):
            continue
        label = label or f"PDF p.{i}"
    elif ch not in a.chapters:
        continue
    for c in chunk(text):
        if len(c) > 100:                                  # skip near-empty bits
            chunks.append({"text": c, "page": label, "pdf_page": i, "chapter": ch})

pages = sorted({c["pdf_page"] for c in chunks})
print(f"Skipped {skipped_toc} contents/index pages")
print(f"Kept {len(pages)} pages -> {len(chunks)} chunks")
if not chunks:
    raise SystemExit("Nothing kept. Check the PDF path, or use --pdf_pages with the PDF page range from your notes.")
print(f"First page kept: PDF p.{pages[0]} (printed Page {chunks[0]['page']}) | last: PDF p.{pages[-1]}")
for ch in a.chapters:
    n = len({c['pdf_page'] for c in chunks if c['chapter'] == ch})
    print(f"  chapter {ch}: {n} pages")
if a.dry_run:
    raise SystemExit("Dry run: nothing embedded.")

client = get_client()
progress = os.path.join(os.path.dirname(INDEX_NPY), "_progress.npy")
n_req = -(-len(chunks) // a.batch)
print(f"Embedding with Gemini: {n_req} requests, ~{n_req * a.pause / 60:.0f} min. "
      "You can stop (Ctrl+C) and re-run: it resumes where it stopped.")
vecs = embed(client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT",
             batch=a.batch, pause=a.pause, progress=progress)
json.dump(chunks, open(INDEX_JSON, "w", encoding="utf-8"), indent=1)
np.save(INDEX_NPY, vecs)
os.remove(progress)
print(f"Index saved: agent/manual_index.json + agent/manual_index.npy ({vecs.shape[0]} vectors x {vecs.shape[1]})")
