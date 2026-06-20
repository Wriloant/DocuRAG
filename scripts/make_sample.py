"""
Regenerate the bilingual (Bangla + English) sample document used in the demo,
as both a PNG and a single-page PDF. Requires assets/NotoSansBengali.ttf.

Run:  python -m scripts.make_sample
"""
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "assets" / "NotoSansBengali.ttf"
OUT_PNG = ROOT / "sample_data" / "weather_notice_bn_en.png"
OUT_PDF = ROOT / "sample_data" / "weather_notice_bn_en.pdf"

LINES = [
    "বাংলাদেশ আবহাওয়া অধিদপ্তর",
    "আজকের পূর্বাভাস: ঢাকায় আকাশ আংশিক মেঘলা থাকতে পারে।",
    "তাপমাত্রা ৩২ ডিগ্রি সেলসিয়াস এবং আর্দ্রতা বেশি।",
    "",
    "Bilingual Notice - Weather Forecast for Dhaka.",
    "Partly cloudy today, temperature around 32 C.",
]


def main():
    font = ImageFont.truetype(str(FONT), 34)
    W = 1100
    H = 100 + 50 * len(LINES)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    y = 40
    for line in LINES:
        d.text((50, y), line, fill="black", font=font)
        y += 50
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_PNG, dpi=(300, 300))

    doc = fitz.open()
    page = doc.new_page(width=W * 0.75, height=H * 0.75)
    page.insert_image(fitz.Rect(0, 0, W * 0.75, H * 0.75), filename=str(OUT_PNG))
    doc.save(OUT_PDF)
    doc.close()
    print("wrote", OUT_PNG.name, "and", OUT_PDF.name)


if __name__ == "__main__":
    main()
