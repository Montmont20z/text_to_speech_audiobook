import os
import re
import subprocess
import torch
import fitz
import soundfile as sf
import numpy as np
from kokoro import KPipeline
import concurrent.futures

# ── CONFIG ───────────────────────────────────────────────────────────────────
PDF_PATH        = "game-engine-architecture.pdf"
OUTPUT_DIR      = "output_wav"
CHUNKS_DIR      = "output_wav/chunks"   # temp per-chunk WAVs
FINAL_OUTPUT    = "Game_Engine_Architecture.m4b"
VOICE           = "af_heart"
SPEED           = 1.0
CHUNK_SIZE      = 600
MAX_CHUNK_WORDS = 800
SAMPLE_RATE     = 24000
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHUNKS_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
os.environ["MIOPEN_FIND_MODE"] = "FAST"


# ── STRUCTURE ─────────────────────────────────────────────────────────────────

def get_structure(doc):
    toc = doc.get_toc()
    chapters = [
        (title, page)
        for level, title, page in toc
        if level == 2 and 22 <= page <= 1180
    ]
    bookmarks = [
        (level, title, page)
        for level, title, page in toc
        if level in (2, 3) and 22 <= page <= 1180
    ]
    return chapters, bookmarks


# ── TEXT ──────────────────────────────────────────────────────────────────────

def extract_text(doc, start_page, end_page):
    text = ""
    for page_num in range(start_page - 1, end_page - 1):
        text += doc.load_page(page_num).get_text()
    return text


def expand_acronyms(text):
    # Spell out uppercase acronyms letter by letter: MMORPG → M M O R P G
    return re.sub(r'\b([A-Z]{2,})\b', lambda m: ' '.join(m.group(1)), text)


EXTENSIONS = r'(py|cpp|h|c|js|ts|json|txt|md|wav|m4b|exe|dll|so|hpp|cs|java|rs)'
def expand_extensions(text):
    # file.py → file dot py
    return re.sub(rf'(\w+)\.({EXTENSIONS})\b', r'\1 dot \2', text)


def clean_text(text):
    # ── Structural cleanup ───────────────────────────────────────────────────
    # Rejoin hyphenated line-breaks
    text = re.sub(r'-\n(\w)', r'\1', text)
    
    # ── Deduplication ────────────────────────────────────────────────────────
    # Remove duplicate consecutive lines (PDF bullet extraction artifact)
    lines = text.split('\n')
    seen = set()
    deduped = []
    for line in lines:
        stripped = line.strip()
        if stripped and stripped in seen:
            continue
        seen.add(stripped)
        deduped.append(line)
    text = '\n'.join(deduped)

    # Collapse single newlines to spaces
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    # Strip bare page numbers
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    # Drop code blocks
    text = re.sub(r'^\s{4,}.*[{};=].*$', '', text, flags=re.MULTILINE)
    # Drop figure/table/listing captions
    text = re.sub(r'^\s*(Figure|Table|Listing|Code)\s+[\d.]+.*$', '', text,
                  flags=re.MULTILINE | re.IGNORECASE)


    # ── TTS normalisation ────────────────────────────────────────────────────
    # Section numbers: 13.4.9 → 13 point 4 point 9
    text = re.sub(r'\b(\d+)\.(\d+)\.(\d+)\b', r'\1 point \2 point \3', text)
    text = re.sub(r'\b(\d+)\.(\d+)\b', r'\1 point \2', text)
    # File extensions: file.py → file dot py
    text = expand_extensions(text)
    # Acronyms: MMORPG → M M O R P G
    text = expand_acronyms(text)

    # ── Whitespace normalisation ─────────────────────────────────────────────
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\n{2,}', '\n\n', text)
    return text.strip()


def chunk_by_words(text):
    words = text.split()
    chunks, current = [], []
    for word in words:
        current.append(word)
        if len(current) >= CHUNK_SIZE and word.endswith(('.', '!', '?')):
            chunks.append(' '.join(current))
            current = []
        elif len(current) >= MAX_CHUNK_WORDS:
            chunks.append(' '.join(current))
            current = []
    if current:
        chunks.append(' '.join(current))
    return [c for c in chunks if c.strip()]


# ── TTS ───────────────────────────────────────────────────────────────────────

def text_to_wav(pipeline, text, output_path, chapter_slug):
    chunks = chunk_by_words(text)
    total = len(chunks)
    print(f"  → {total} chunks")

    all_audio = []
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    write_futures = []

    for i, chunk in enumerate(chunks):
        chunk_path = os.path.join(CHUNKS_DIR, f"{chapter_slug}_chunk{i:04d}.wav")

        if os.path.exists(chunk_path):
            print(f"  chunk {i+1}/{total} [cached]")
            audio, _ = sf.read(chunk_path, dtype="float32")
            all_audio.append(audio)
            continue

        print(f"  chunk {i+1}/{total}...")
        chunk_audio = []
        generator = pipeline(chunk, voice=VOICE, speed=SPEED)
        for _, _, audio in generator:
            if audio is not None:
                chunk_audio.append(audio.cpu().numpy() if torch.is_tensor(audio) else audio)

        if not chunk_audio:
            print(f"  ✗ chunk {i+1} produced no audio, skipping")
            continue

        combined_chunk = np.concatenate(chunk_audio)
        all_audio.append(combined_chunk)

        # Write in background — don't block next GPU chunk
        future = executor.submit(sf.write, chunk_path, combined_chunk, SAMPLE_RATE)
        write_futures.append(future)

    # Wait for all writes to finish before combining
    concurrent.futures.wait(write_futures)
    executor.shutdown(wait=False)

    if not all_audio:
        print("  ✗ No audio generated")
        return 0

    combined = np.concatenate(all_audio)
    sf.write(output_path, combined, SAMPLE_RATE)
    duration = len(combined) / SAMPLE_RATE
    print(f"  ✓ Saved: {output_path} ({duration:.1f}s)")

    for i in range(total):
        chunk_path = os.path.join(CHUNKS_DIR, f"{chapter_slug}_chunk{i:04d}.wav")
        if os.path.exists(chunk_path):
            os.remove(chunk_path)

    return duration


# ── M4B ───────────────────────────────────────────────────────────────────────

def get_wav_duration(path):
    return sf.info(path).duration


def build_m4b(wav_files, chapter_durations, bookmarks, chapters_raw, total_pages):
    print("\nBuilding M4B...")

    concat_path = os.path.join(OUTPUT_DIR, "concat.txt")
    with open(concat_path, "w") as f:
        for wav in wav_files:
            f.write(f"file '{os.path.abspath(wav)}'\n")

    merged_wav = os.path.join(OUTPUT_DIR, "merged.wav")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", concat_path, "-c", "copy", merged_wav
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    chapter_start_ms = []
    cumulative = 0.0
    for i in range(len(chapters_raw)):
        chapter_start_ms.append(cumulative * 1000)
        if i < len(chapter_durations):
            cumulative += chapter_durations[i]

    def page_to_ms(target_page):
        idx = 0
        for i, (_, page) in enumerate(chapters_raw):
            if page <= target_page:
                idx = i
            else:
                break
        start_page = chapters_raw[idx][1]
        end_page   = chapters_raw[idx + 1][1] if idx + 1 < len(chapters_raw) else total_pages
        span       = max(end_page - start_page, 1)
        fraction   = (target_page - start_page) / span
        dur_ms     = (chapter_durations[idx] * 1000) if idx < len(chapter_durations) else 0
        return chapter_start_ms[idx] + fraction * dur_ms

    metadata_path = os.path.join(OUTPUT_DIR, "metadata.txt")
    with open(metadata_path, "w") as f:
        f.write(";FFMETADATA1\n")
        f.write("title=Game Engine Architecture\n")
        f.write("artist=Jason Gregory\n")
        f.write("genre=Audiobook\n\n")
        for level, title, page in bookmarks:
            start_ms = int(page_to_ms(page))
            f.write("[CHAPTER]\n")
            f.write("TIMEBASE=1/1000\n")
            f.write(f"START={start_ms}\n")
            f.write(f"END={start_ms + 1}\n")
            f.write(f"title={title}\n\n")

    subprocess.run([
        "ffmpeg", "-y",
        "-i", merged_wav,
        "-i", metadata_path,
        "-map_metadata", "1",
        "-codec:a", "aac",
        "-b:a", "64k",
        "-movflags", "+faststart",
        FINAL_OUTPUT
    ], check=True)

    print(f"\n✓ Done: {FINAL_OUTPUT}")
    os.remove(merged_wav)
    os.remove(concat_path)


# ── MAIN ──────────────────────────────────────────────────────────────────────

def slugify(title):
    title = re.sub(r'^\d+[\s.]*', '', title)
    title = re.sub(r'[^\w\s-]', '', title)
    return re.sub(r'\s+', '_', title.strip())


def main():
    print("Loading Kokoro pipeline...")
    pipeline = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M', device=device)

    print(f"Opening: {PDF_PATH}")
    doc = fitz.open(PDF_PATH)
    total_pages = doc.page_count

    chapters, bookmarks = get_structure(doc)
    print(f"Found {len(chapters)} chapters, {len(bookmarks)} bookmarks\n")

    wav_files         = []
    chapter_durations = []

    for i, (title, start_page) in enumerate(chapters):
        end_page = chapters[i + 1][1] if i + 1 < len(chapters) else total_pages + 1

        chapter_slug = f"{i+1:02d}_{slugify(title)}"
        filename     = f"{chapter_slug}.wav"
        output_path  = os.path.join(OUTPUT_DIR, filename)
        wav_files.append(output_path)

        if os.path.exists(output_path):
            duration = get_wav_duration(output_path)
            chapter_durations.append(duration)
            print(f"[SKIP] {filename} ({duration:.1f}s)")
            continue

        print(f"[{i+1:02d}/{len(chapters)}] {title} (pages {start_page}–{end_page - 1})")

        text = clean_text(extract_text(doc, start_page, end_page))

        if not text:
            print("  ✗ No text extracted, skipping")
            chapter_durations.append(0)
            continue

        duration = text_to_wav(pipeline, text, output_path, chapter_slug)
        chapter_durations.append(duration)

    build_m4b(wav_files, chapter_durations, bookmarks, chapters, total_pages)


if __name__ == "__main__":
    main()