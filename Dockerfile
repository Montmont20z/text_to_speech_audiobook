FROM rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0

# System deps (ffmpeg for m4b building)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Python deps — baked into the image, never reinstalled
RUN pip install --no-cache-dir \
    kokoro \
    soundfile \
    pymupdf \
    spacy \
    && python -m spacy download en_core_web_sm

ENV MIOPEN_FIND_MODE=FAST
ENV TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

WORKDIR /workspace