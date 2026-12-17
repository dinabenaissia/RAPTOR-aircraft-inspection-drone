"""RAG toolbox: read the FAA manual, cut it into chunks, embed them with Gemini, search them.
Used by build_index.py (once) and by agent.py / ask.py (every time)."""
import json, os, re, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
INDEX_JSON = os.path.join(HERE, "manual_index.json")
INDEX_NPY = os.path.join(HERE, "manual_index.npy")
EMBED_MODEL = "gemini-embedding-001"
DIM = 768
MANUAL = "FAA AC 43.13-1B"
PAGE_RE = re.compile(r"Page\s+(\d{1,2})\s*-\s*(\d{1,3})")

try:                                    # read GEMINI_API_KEY (and optional RAPTOR_MODEL) from .env
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

def get_client():
    """Gemini client, with the key read from the project's .env file."""
    from google import genai
    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY not found - check the .env file at the project root.")
    return genai.Client()

def call_with_retry(fn, tries=6, wait=60):
    """Free-tier limits can refuse a request for a moment: wait and try again."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            if i == 0:
                print("  Gemini refused the request. Full message:\n  " + msg[:600])
            if i == tries - 1:
                raise
            if "limit: 0" in msg:
                raise SystemExit("Your key has NO free quota for this model (limit: 0). See the troubleshooting table.")
            print(f"  Retrying in {wait}s (attempt {i + 2}/{tries})...")
            time.sleep(wait)

def embed(client, texts, task, batch=20, pause=0, progress=None):
    """Embed texts in small batches. `pause` = seconds between batches (free-tier friendly).
    `progress` = optional file where finished vectors are saved, so an interrupted run can resume."""
    from google.genai import types
    out = []
    if progress and os.path.exists(progress):
        out = np.load(progress).tolist()
        print(f"  Resuming: {len(out)} of {len(texts)} already done")
    for i in range(len(out), len(texts), batch):
        part = texts[i:i + batch]
        res = call_with_retry(lambda: client.models.embed_content(
            model=EMBED_MODEL, contents=part,
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=DIM)))
        out += [e.values for e in res.embeddings]
        if progress:
            np.save(progress, np.array(out, dtype=np.float32))
            print(f"  {len(out)}/{len(texts)} embedded")
        if pause and len(out) < len(texts):
            time.sleep(pause)
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)      # normalise (needed for 768 dims)

def page_label(text):
    """The printed page number, e.g. 'Page 4-12' -> (4, '4-12'). Footer = last match on the page."""
    m = PAGE_RE.findall(text)
    if not m:
        return None, None
    ch, pg = m[-1]
    return int(ch), f"{ch}-{pg}"

def chunk(text, size=1200, overlap=200):
    text = re.sub(r"\s+", " ", text).strip()
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), size - overlap)]

class ManualIndex:
    def __init__(self):
        if not os.path.exists(INDEX_JSON):
            raise SystemExit("No index found. Run: python agent/build_index.py")
        self.chunks = json.load(open(INDEX_JSON, encoding="utf-8"))
        self.vectors = np.load(INDEX_NPY)

    def search(self, client, query, k=4):
        q = embed(client, [query], "RETRIEVAL_QUERY")[0]
        scores = self.vectors @ q                              # cosine similarity
        best = np.argsort(-scores)[:k]
        return [dict(self.chunks[i], score=round(float(scores[i]), 3)) for i in best]
