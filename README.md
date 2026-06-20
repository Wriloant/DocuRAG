# Local OCR & Dynamic RAG System

**Assessment 3 — a fully local, multilingual (Bangla + English) document-search system.**

Upload a scanned PDF or image → it is OCR-ed **on the machine** (no cloud), chunked,
embedded, and stored with metadata → then ask natural-language questions in Bangla
or English, optionally narrowed by **manual filters** (date / type / language) that
run *alongside* semantic similarity.

> **Everything is local.** OCR (Tesseract), embeddings (BAAI/bge-m3 via
> sentence-transformers), the vector store (Chroma), and answer generation (Ollama)
> all run on your hardware. No document text is ever sent to an external/commercial API.

---

## 1. Architecture

```
                          ┌─────────────────────────── INGEST ───────────────────────────┐
  upload (PDF / image) ─► │  OCR (Tesseract ben+eng)        digital-text fast path for     │
                          │      │   scanned pages only         born-digital PDFs           │
                          │      ▼                                                          │
                          │  language detect (bn/en/mixed) ─► sentence-aware chunking ─►    │
                          │  embed (bge-m3) ─► store                                        │
                          └───────────────┬───────────────────────────────────────────────┘
                                          ▼
                    ┌─────────────── STORAGE ───────────────┐
                    │  SQLite `documents`  (doc-level meta)  │
                    │  Chroma `doc_chunks` (vectors + meta)  │
                    └───────────────┬───────────────────────┘
                                    ▼
   query + filters ─► ┌──────────── SEARCH (hybrid) ─────────────┐
                      │  metadata WHERE filter  →  vector kNN     │ ─► top-k chunks ─►
                      │  (pre-filter)              (cosine / HNSW) │    Ollama LLM  ─► grounded answer
                      └───────────────────────────────────────────┘    (extractive fallback)
```

FastAPI backend, served with an interactive Swagger UI at `/docs` and a minimal
web UI at `/`.

---

## 2. Repository structure

```
local-ocr-rag/
├── app/
│   ├── config.py        # env-driven settings
│   ├── ocr.py           # Tesseract OCR (image + PDF, digital-text fast path)
│   ├── language.py      # script-based bn/en/mixed detection
│   ├── chunking.py      # multilingual sentence-aware chunker
│   ├── embeddings.py    # bge-m3 (prod) + offline hashing fallback
│   ├── store.py         # SQLite documents + Chroma chunks + hybrid WHERE builder
│   ├── llm.py           # Ollama generation + extractive fallback
│   ├── rag.py           # ingest() / search() orchestration
│   ├── schemas.py       # API models
│   └── main.py          # FastAPI app + endpoints
├── static/index.html    # minimal upload + search UI
├── scripts/
│   ├── make_sample.py   # regenerate the bilingual sample doc
│   └── seed.py          # ingest the sample docs
├── tests/test_pipeline.py   # offline end-to-end smoke test
├── sample_data/         # bundled Bangla+English sample (PNG + PDF)
├── assets/              # Noto Sans Bengali font (sample generation)
├── Dockerfile           # installs Tesseract + Bangla data + app
├── docker-compose.yml   # app + optional local Ollama
├── requirements.txt
└── .env.example
```

---

## 3. Setup & run

### Option A — Docker (recommended; Tesseract + Ollama handled for you)

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.1   # one-time model pull
# open http://localhost:8000   (UI)   or   http://localhost:8000/docs
```

### Option B — Local

```bash
# 1. system OCR engine + Bangla data
sudo apt-get install tesseract-ocr tesseract-ocr-ben tesseract-ocr-eng   # Debian/Ubuntu
#   macOS:  brew install tesseract tesseract-lang

# 2. python deps
pip install -r requirements.txt

# 3. (optional, for generated answers) install Ollama and pull a model
#    https://ollama.com  ->  ollama pull llama3.1   (or: aya / qwen2.5 for stronger Bangla)

# 4. run
uvicorn app.main:app --reload
python -m scripts.seed        # load the sample docs
```

No Ollama? The system still works — retrieval runs and answers fall back to the
top extracted passages. No model download at all? Set `EMBED_BACKEND=hash` for the
offline embedder (used by the test suite).

```bash
python -m tests.test_pipeline   # fully offline end-to-end check
```

---

## 4. Local OCR — choice, trade-offs, Bangla accuracy *(Must Explain)*

**Choice: Tesseract 5 with the `ben` + `eng` traineddata,** driven via `pytesseract`,
combined with a **digital-text fast path**: for born-digital PDFs the existing text
layer is read directly (instant, error-free) and OCR is spent only on genuinely
scanned pages.

**Why Tesseract over the alternatives**

| Engine | Verdict |
|---|---|
| **Tesseract 5** ✅ | Mature LSTM engine, first-class **Bangla** traineddata, trivial to install/Dockerize, CPU-only, zero network. Best effort-to-reliability for this task. |
| **Surya** | Often higher accuracy on complex layouts and a strong Bangla option, but heavier (GPU-friendly, larger deps). A clean drop-in upgrade — `ocr.py` isolates extraction behind one function, so swapping engines touches one file. |
| **Vision-LLM OCR** (e.g. local Qwen2-VL) | Highest ceiling on messy scans, but large VRAM and much slower per page — overkill here. |

**Measured Bangla accuracy (bundled bilingual sample, clean 300-DPI render).**
On the bundled `weather_notice` document the OCR is near-perfect; the two errors
are exactly the classic Bangla failure modes:

| Ground truth | OCR output | Error type |
|---|---|---|
| পূর্বাভাস | পুর্বাভাস | vowel sign **ূ → ু** misread |
| আর্দ্রতা | আর্জরতা | conjunct **দ্র** mis-segmented |

English came back verbatim. So the honest characterisation is: **high word accuracy
on clean printed Bangla, with predictable slips on stacked conjuncts (যুক্তাক্ষর) and
near-identical vowel signs**, degrading on low-DPI/skewed scans. Trade-offs that
matter in practice: Tesseract needs reasonable DPI (≥300) and de-skewed input, and
it has no layout understanding, so multi-column scans benefit from pre-segmentation.
Mitigations already in place: high render DPI and the digital-text fast path that
sidesteps OCR error entirely whenever a real text layer exists.

---

## 5. Chunking & embedding for a bilingual corpus *(Must Explain)*

**Chunking — sentence-aware, both scripts.** A blind fixed-width cut routinely
slices a Bangla word or an English sentence in half and corrupts the embedding at
both ends. Instead the text is split on sentence boundaries for *both* languages —
the Bangla **danda `।`** and Western `.?!`, plus blank lines — then sentences are
greedily packed to ~**700 characters** with a **120-character overlap** carried from
the previous chunk's tail. The overlap means an answer that straddles a boundary is
still fully present in at least one chunk. Size is a deliberate balance: large enough
to keep a coherent idea intact, small enough that one chunk embeds to one topic
rather than averaging several.

**Embedding model — `BAAI/bge-m3`.** It is chosen for three properties that a
Bangla/English corpus specifically needs:

1. **Genuine multilingual coverage** (100+ languages incl. Bangla) — many popular
   English-first models barely move on Bangla text.
2. **A single shared vector space across languages**, so an English query can
   retrieve a Bangla chunk and vice-versa — essential when documents mix scripts.
3. **Normalised embeddings** that pair naturally with cosine similarity in Chroma.

The embedding layer is pluggable (`embeddings.py`): `BAAI/bge-m3` in production, and
a deterministic **offline hashing embedder** for air-gapped/CI runs so the full
pipeline stays testable without any download. Stronger multilingual swaps
(`intfloat/multilingual-e5-large`) are one config line away.

---

## 6. Hybrid search — metadata filtering + vector similarity *(Must Explain)*

The manual filters and the semantic query are **not** two separate searches that get
merged afterwards. They run as **one operation inside Chroma**: the metadata `where`
clause **pre-filters** the candidate set, and the HNSW index then ranks only those
survivors by cosine similarity to the query vector.

```
user filters ─► Store.build_where(...) ─►  where = {
                                              "$and": [
                                                {"language": {"$eq": "bn"}},
                                                {"doc_date": {"$gte": 20240101}}
                                              ]}
query text   ─► embed ─► col.query(query_embeddings=[v], where=where, n_results=k)
                                   └── pre-filter ──┘ └──── kNN over survivors ────┘
```

**Why pre-filter rather than post-filter:** a strict filter must be a hard
constraint. If we ranked by similarity first and filtered after, a semantically
closer but *disallowed* chunk (wrong language, out-of-range date) could crowd out
the valid results before the filter ever ran. Pre-filtering guarantees similarity is
only ever computed over documents the user actually permitted — the filter can never
be "out-voted" by the vector score.

**Schema that makes this work**

*SQLite `documents`* (system of record, one row per file):
`id, filename, doc_type, doc_date (YYYYMMDD), language, num_pages, num_chunks,
char_count, created_at, full_text`.

*Chroma `doc_chunks`* (one record per chunk): the vector + chunk text +
`{doc_id, filename, doc_type, doc_date:int, language, page, chunk_index}`.

Storing `doc_date` as an **integer `YYYYMMDD`** is the key detail that lets Chroma do
`$gte`/`$lte` **range** filters on dates, not just equality.

---

## 7. API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/ingest` | Upload a PDF/image (+ `doc_type`, `doc_date`); OCR + chunk + embed + store. |
| POST | `/api/search` | `{query, language?, doc_type?, date_from?, date_to?, top_k?}` → grounded answer + sources. |
| GET | `/api/documents` | List ingested documents. |
| GET | `/api/stats` | Counts + languages present. |
| GET | `/api/health` | Active backends. |

Interactive docs at **`/docs`**.

Example:

```bash
curl -F "file=@sample_data/weather_notice_bn_en.png" -F "doc_type=notice" \
     -F "doc_date=20240310" http://localhost:8000/api/ingest

curl -X POST http://localhost:8000/api/search -H "Content-Type: application/json" \
     -d '{"query":"ঢাকার তাপমাত্রা কত?","language":"mixed","date_from":20240101}'
```

---

## 8. What was verified vs. what downloads on first run

Verified end-to-end on a clean machine while building this:

- ✅ **Bangla + English OCR** via Tesseract on the real sample image/PDF.
- ✅ **Chunking, language detection, SQLite + Chroma storage**, and the **hybrid
  metadata-filter + vector retrieval** (offline test suite passes — the `language=bn`
  + `date≥2024` filter correctly excludes out-of-scope docs).

Downloads automatically on your first local run (needs internet once):

- `BAAI/bge-m3` weights (~2 GB) via sentence-transformers — improves retrieval
  quality far above the offline hashing fallback used in tests.
- An Ollama model (e.g. `llama3.1`) for generated answers — without it, the system
  returns the top retrieved passages instead.

---

## 9. Demo video flow (suggested)

1. `docker compose up` — show the logs proving OCR/embeddings run **locally**.
2. Upload the bundled **Bangla** notice in the UI; show the ingest result
   (language detected, chunks created).
3. Ask a Bangla question (`ঢাকার তাপমাত্রা কত?`) → grounded answer + source chunk.
4. Add a **manual filter** (e.g. `language=bn`, `date_from=20240101`) and re-run to
   show out-of-scope documents being excluded.
5. Open `/docs` to show the API surface.
