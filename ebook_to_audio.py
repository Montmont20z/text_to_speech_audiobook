import fitz
import os
import re
import soundfile as sf
import numpy as np
from kokoro_onnx import Kokoro

# ── CONFIG ──────────────────────────────────────────────────────────────────
PDF_PATH = "game-engine-architecture.pdf"
OUTPUT_DIR = "output_mp3"
VOICE = "af_heart"   # English female, natural sounding
SPEED = 1.0          # 1.0 = normal, 1.2 = slightly faster for commute
CHUNK_SIZE = 300     # words per chunk
# ────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_chapters(doc):
    toc = doc.get_toc()
    chapters = [
        (title, page)
        for level, title, page in toc
        if level == 2 and 22 <= page <= 1180
    ]
    return chapters


def extract_text(doc, start_page, end_page):
    text = ""
    for page_num in range(start_page - 1, end_page - 1):
        page = doc.load_page(page_num)
        text += page.get_text()
    return text


def clean_text(text):
    text = re.sub(r'-\n(\w)', r'\1', text)
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\n{2,}', '\n\n', text)
    return text.strip()


def chunk_by_words(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    chunks = []
    current = []

    for word in words:
        current.append(word)
        if len(current) >= chunk_size and word.endswith(('.', '!', '?')):
            chunks.append(' '.join(current))
            current = []

    if current:
        chunks.append(' '.join(current))

    return chunks


def text_to_wav(kokoro, text, output_path):
    chunks = chunk_by_words(text)
    total = len(chunks)
    print(f"  → {total} chunks")

    all_audio = []

    for i, chunk in enumerate(chunks):
        print(f"  chunk {i+1}/{total}...", end="\r")
        if not chunk.strip():
            continue
        samples, sample_rate = kokoro.create(chunk, voice=VOICE, speed=SPEED, lang="en-us")
        all_audio.append(samples)

    if not all_audio:
        print("  ✗ No audio generated")
        return

    combined = np.concatenate(all_audio)
    sf.write(output_path, combined, sample_rate)
    print(f"  ✓ Saved: {output_path}        ")


def slugify(title):
    title = re.sub(r'[^\w\s-]', '', title)
    title = re.sub(r'\s+', '_', title.strip())
    return title


def main():
    print("Loading Kokoro model...")
    kokoro = Kokoro.from_session("kokoro-v1.0.onnx", "voices-v1.0.bin")

    print(f"Opening: {PDF_PATH}")
    doc = fitz.open(PDF_PATH)
    total_pages = doc.page_count

    chapters = get_chapters(doc)
    print(f"Found {len(chapters)} chapters\n")

    for i, (title, start_page) in enumerate(chapters):
        if i + 1 < len(chapters):
            end_page = chapters[i + 1][1]
        else:
            end_page = total_pages + 1

        filename = f"{i+1:02d}_{slugify(title)}.wav"
        output_path = os.path.join(OUTPUT_DIR, filename)

        if os.path.exists(output_path):
            print(f"[SKIP] {filename} already exists")
            continue

        print(f"[{i+1:02d}/{len(chapters)}] {title} (pages {start_page}–{end_page - 1})")

        text = extract_text(doc, start_page, end_page)
        text = clean_text(text)

        if not text.strip():
            print("  ✗ No text extracted, skipping")
            continue

        text_to_wav(kokoro, text, output_path)

    print("\nDone! Files saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()