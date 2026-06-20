"""
Seed the store with the bundled sample documents so the demo has content.

Run:  python -m scripts.seed
"""
from app import rag


SAMPLES = [
    ("sample_data/weather_notice_bn_en.png", "weather_notice.png", "notice", 20240310),
    ("sample_data/weather_notice_bn_en.pdf", "weather_notice.pdf", "notice", 20240310),
]


def main():
    for path, name, dtype, ddate in SAMPLES:
        try:
            info = rag.ingest_file(path, name, dtype, ddate)
            print(f"ingested {name}: {info['language']}, "
                  f"{info['chunks']} chunks  (embedder: {info['embedder']})")
        except FileNotFoundError:
            print(f"skip {path} (not found - run scripts/make_sample.py first)")


if __name__ == "__main__":
    main()
