import fitz
import os
import re
import subprocess
import soundfile as sf
import numpy as np
from kokoro_onnx import Kokoro
import onnxruntime as rt

# ── CONFIG ───────────────────────────────────────────────────────────────────
PDF_PATH       = "game-engine-architecture.pdf"
OUTPUT_DIR     = "output_mp3"
FINAL_OUTPUT   = "Game_Engine_Architecture.m4b"
VOICE          = "af_heart"
SPEED          = 1.0
CHUNK_SIZE     = 250   # words — soft target, splits at sentence boundary
MAX_CHUNK_WORDS = 500  # hard cap so ONNX never gets huge inputs
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── STRUCTURE ─────────────────────────────────────────────────────────────────

def get_structure(doc):
    toc = doc.get_toc()

    # L2 only → one WAV file per chapter
    chapters = [
        (title, page)
        for level, title, page in toc
        if level == 2 and 22 <= page <= 1180
    ]

    # L2 + L3 → fine-grained bookmarks inside the m4b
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


def clean_text(text):
    # Rejoin hyphenated line-breaks
    text = re.sub(r'-\n(\w)', r'\1', text)
    # Collapse single newlines to spaces
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    # Strip bare page numbers
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    # Drop code blocks (lines indented 4+ spaces that look like code)
    text = re.sub(r'^\s{4,}.*[{};=].*$', '', text, flags=re.MULTILINE)
    # Drop figure/table/listing captions
    text = re.sub(r'^\s*(Figure|Table|Listing|Code)\s+[\d.]+.*$', '', text,
                  flags=re.MULTILINE | re.IGNORECASE)
    # Normalise whitespace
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
        elif len(current) >= MAX_CHUNK_WORDS:   # hard cap — don't wait for '.'
            chunks.append(' '.join(current))
            current = []

    if current:
        chunks.append(' '.join(current))

    return [c for c in chunks if c.strip()]


# ── TTS ───────────────────────────────────────────────────────────────────────

def text_to_wav(kokoro, text, output_path):
    chunks = chunk_by_words(text)
    total = len(chunks)
    print(f"  → {total} chunks")

    all_audio = []
    sample_rate = None

    for i, chunk in enumerate(chunks):
        print(f"  chunk {i+1}/{total}...", end="\r")
        samples, sr = kokoro.create(chunk, voice=VOICE, speed=SPEED, lang="en-us")
        all_audio.append(samples)
        if sample_rate is None:
            sample_rate = sr

    if not all_audio:
        print("  ✗ No audio generated")
        return 0

    combined = np.concatenate(all_audio)
    sf.write(output_path, combined, sample_rate)
    duration = len(combined) / sample_rate
    print(f"  ✓ Saved: {output_path} ({duration:.1f}s)        ")
    return duration


# ── M4B ───────────────────────────────────────────────────────────────────────

def get_wav_duration(path):
    return sf.info(path).duration


def build_m4b(wav_files, chapter_durations, bookmarks, chapters_raw, total_pages):
    print("\nBuilding M4B...")

    # --- concat list for ffmpeg
    concat_path = os.path.join(OUTPUT_DIR, "concat.txt")
    with open(concat_path, "w") as f:
        for wav in wav_files:
            f.write(f"file '{os.path.abspath(wav)}'\n")

    # --- merge all WAVs into one
    merged_wav = os.path.join(OUTPUT_DIR, "merged.wav")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", concat_path, "-c", "copy", merged_wav
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # --- compute chapter start times (ms)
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

    # --- ffmpeg metadata with chapter markers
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
            f.write(f"END={start_ms + 1}\n")   # ffmpeg fixes END automatically
            f.write(f"title={title}\n\n")

    # --- encode to M4B (AAC inside MPEG-4 container)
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
    title = re.sub(r'^\d+[\s.]*', '', title)   # strip leading "1 " or "1. "
    title = re.sub(r'[^\w\s-]', '', title)
    return re.sub(r'\s+', '_', title.strip())


def main():
    print("Loading Kokoro model...")
    # Inject threading config before Kokoro creates its session
    _original_session = rt.InferenceSession
    def _patched_session(model_path, providers=None, **kwargs):
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 12  # all threads within a single op
        opts.inter_op_num_threads = 2   # parallelism across ops
        return _original_session(model_path, sess_options=opts, providers=providers, **kwargs)
    rt.InferenceSession = _patched_session
    kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")

    print(f"Opening: {PDF_PATH}")
    doc = fitz.open(PDF_PATH)
    total_pages = doc.page_count

    chapters, bookmarks = get_structure(doc)
    print(f"Found {len(chapters)} chapters, {len(bookmarks)} bookmarks\n")

    wav_files         = []
    chapter_durations = []

    for i, (title, start_page) in enumerate(chapters):
        end_page = chapters[i + 1][1] if i + 1 < len(chapters) else total_pages + 1

        filename    = f"{i+1:02d}_{slugify(title)}.wav"
        output_path = os.path.join(OUTPUT_DIR, filename)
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

        duration = text_to_wav(kokoro, text, output_path)
        chapter_durations.append(duration)

    build_m4b(wav_files, chapter_durations, bookmarks, chapters, total_pages)


if __name__ == "__main__":
    main()