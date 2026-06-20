"""
End-to-end smoke test that runs fully offline (hashing embedder + extractive
answer). Proves the architecture: ingest -> store -> hybrid filter + retrieve.

Run:  python -m tests.test_pipeline
"""
import os
import tempfile

# Force offline, deterministic backends for the test BEFORE importing the app.
os.environ["EMBED_BACKEND"] = "hash"
os.environ["LLM_BACKEND"] = "extractive"

# Use a throwaway storage dir so the test never touches real data.
_tmp = tempfile.mkdtemp(prefix="ragtest_")
os.environ["STORAGE_DIR"] = _tmp
os.environ["CHROMA_DIR"] = os.path.join(_tmp, "chroma")
os.environ["SQLITE_PATH"] = os.path.join(_tmp, "documents.db")
os.environ["UPLOAD_DIR"] = os.path.join(_tmp, "uploads")

from app import rag                                    # noqa: E402
from app.chunking import chunk_text                    # noqa: E402
from app.language import detect_language               # noqa: E402


def _write(text):
    p = os.path.join(_tmp, f"doc_{abs(hash(text))%9999}.txt")
    open(p, "w", encoding="utf-8").write(text)
    return p


def main():
    # --- unit checks -------------------------------------------------------
    assert detect_language("বাংলাদেশ আবহাওয়া") == "bn"
    assert detect_language("hello world") == "en"
    assert detect_language("Dhaka শহর mixed") == "mixed"
    assert len(chunk_text("আমি বাংলায় কথা বলি। " * 200)) > 1
    print("[ok] language detection + chunking")

    # --- ingest three docs with different metadata -------------------------
    bn_notice = ("আবহাওয়া পূর্বাভাস। আজ ঢাকায় তাপমাত্রা ৩২ ডিগ্রি সেলসিয়াস "
                 "থাকবে এবং আকাশ আংশিক মেঘলা থাকতে পারে।")
    en_invoice = ("Invoice INV-2023-08. Total amount payable is 4500 BDT for "
                  "cloud hosting services rendered in August.")
    bn_invoice = ("চালান নম্বর ১২৩। মোট প্রদেয় পরিমাণ ৭৮০০ টাকা। সেবা: "
                  "সফটওয়্যার রক্ষণাবেক্ষণ।")

    rag.ingest_file(_write(bn_notice), "weather.txt", "notice", 20240115)
    rag.ingest_file(_write(en_invoice), "invoice_en.txt", "invoice", 20230820)
    rag.ingest_file(_write(bn_invoice), "invoice_bn.txt", "invoice", 20240501)
    print("[ok] ingested 3 documents")

    # --- hybrid search: filter language=bn AND date >= 2024-01-01 ----------
    res = rag.search("কত টাকা প্রদেয়?", language="bn", date_from=20240101)
    files = {s["filename"] for s in res["sources"]}
    print("  filtered sources:", files)
    assert "invoice_en.txt" not in files, "English doc must be excluded by filter"
    assert all(s["language"] == "bn" for s in res["sources"])
    print("[ok] hybrid metadata filter excluded out-of-scope docs")

    # --- filter by doc_type=invoice ----------------------------------------
    res2 = rag.search("total amount", doc_type="invoice")
    assert all(s["doc_type"] == "invoice" for s in res2["sources"])
    print("[ok] doc_type filter works")

    print("\nALL CHECKS PASSED  |  storage:", _tmp)


if __name__ == "__main__":
    main()
