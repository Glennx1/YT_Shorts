"""
transcribe.py — word-level transcript, either via faster-whisper (CPU)
or OpenVINO targeting your Arc iGPU.

faster-whisper's backend (CTranslate2) only supports NVIDIA CUDA or
CPU — it can't see the Arc GPU at all. To actually use the iGPU, we
route through OpenVINO instead (Intel's own inference runtime), via
optimum-intel's OVModelForSpeechSeq2Seq. Same Whisper model, just a
different execution engine.

Set BACKEND = "openvino" once you've followed the OpenVINO setup in
the README (needs the optimum-intel + openvino packages, and an
up-to-date Intel graphics driver). Leave it "cpu" and everything works
out of the box with no extra setup, just slower.
"""

import json
import os

BACKEND = "cpu"  # "cpu" (faster-whisper) | "openvino" (Arc iGPU via OpenVINO)
MODEL_SIZE = "small"  # base | small | medium
OV_DEVICE = "GPU"  # "GPU" targets the Arc iGPU. "NPU" also works on your chip
                    # for some model sizes if you want to try offloading there instead.

_HF_MODEL_IDS = {
    "base": "openai/whisper-base",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
}


def _transcribe_cpu(filepath: str) -> list[dict]:
    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(filepath, word_timestamps=True, vad_filter=True)

    words = []
    for seg in segments:
        for w in seg.words:
            words.append({"word": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2)})
    return words


def _transcribe_openvino(filepath: str) -> list[dict]:
    """
    Runs Whisper on the Arc iGPU via OpenVINO. First run for a given
    model size will export/convert + cache an OpenVINO IR version of
    the model to ./ov_models/ — that conversion step is one-time and
    can take a minute or two; every run after that loads the cached
    version and is fast.
    """
    from optimum.intel import OVModelForSpeechSeq2Seq
    from transformers import AutoProcessor, pipeline
    import librosa

    model_id = _HF_MODEL_IDS[MODEL_SIZE]
    ov_cache = os.path.join("ov_models", MODEL_SIZE)

    if os.path.exists(ov_cache):
        model = OVModelForSpeechSeq2Seq.from_pretrained(ov_cache, device=OV_DEVICE)
    else:
        model = OVModelForSpeechSeq2Seq.from_pretrained(model_id, export=True, device=OV_DEVICE)
        os.makedirs(ov_cache, exist_ok=True)
        model.save_pretrained(ov_cache)

    processor = AutoProcessor.from_pretrained(model_id)

    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=30,
        return_timestamps="word",
    )

    audio, _sr = librosa.load(filepath, sr=16000)
    result = asr(audio)

    words = []
    for chunk in result["chunks"]:
        start, end = chunk["timestamp"]
        if start is None or end is None:
            continue  # OpenVINO/HF occasionally leaves the last chunk's end as None
        words.append({"word": chunk["text"].strip(), "start": round(start, 2), "end": round(end, 2)})
    return words


def transcribe(filepath: str, cache_path: str | None = None) -> list[dict]:
    """
    Returns a flat list of word dicts:
    [{"word": "hello", "start": 0.12, "end": 0.45}, ...]

    Caches to cache_path (JSON) if given, so re-runs on the same video
    skip the (slowest) transcription step entirely.
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)

    if BACKEND == "openvino":
        words = _transcribe_openvino(filepath)
    else:
        words = _transcribe_cpu(filepath)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(words, f, indent=2)

    return words


def words_to_transcript_text(words: list[dict]) -> str:
    """Flattens word list into a plain readable transcript with timestamps
    every ~10s, used as input to the highlight-picking LLM step."""
    lines = []
    last_marked = -10
    buffer = []
    for w in words:
        buffer.append(w["word"])
        if w["start"] - last_marked >= 10:
            lines.append(f"[{w['start']:.0f}s] " + " ".join(buffer))
            buffer = []
            last_marked = w["start"]
    if buffer:
        lines.append(" ".join(buffer))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    result = transcribe(sys.argv[1])
    print(json.dumps(result[:20], indent=2))
