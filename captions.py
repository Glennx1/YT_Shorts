"""
captions.py — builds Opus/CapCut-style word-highlight captions (an .ass
subtitle file with karaoke timing) and burns them into the final clip.
"""

import subprocess
import os

WORDS_PER_LINE = 4
FONT_SIZE = 72
FONT_NAME = "Arial Black"

USE_QSV = False  # keep in sync with reframe.py's USE_QSV — native Windows only


def _video_encode_args() -> list[str]:
    if USE_QSV:
        return ["-c:v", "h264_qsv", "-preset", "fast", "-global_quality", "20"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{size},&H00FFFFFF,&H0000FFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,4,0,2,60,60,220,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:01d}:{m:02d}:{s:05.2f}"


def words_in_range(all_words: list[dict], start: float, end: float) -> list[dict]:
    """Pulls words within [start, end] and rebases their timestamps to 0."""
    out = []
    for w in all_words:
        if w["start"] >= start and w["end"] <= end + 0.2:
            out.append({
                "word": w["word"],
                "start": w["start"] - start,
                "end": w["end"] - start,
            })
    return out


def build_ass(words: list[dict], out_path: str):
    lines = [ASS_HEADER.format(font=FONT_NAME, size=FONT_SIZE)]

    for i in range(0, len(words), WORDS_PER_LINE):
        chunk = words[i:i + WORDS_PER_LINE]
        if not chunk:
            continue
        line_start = chunk[0]["start"]
        line_end = chunk[-1]["end"]

        # One event per active word, showing the full chunk with the
        # current word highlighted (this is the "pop" karaoke look).
        for idx, w in enumerate(chunk):
            text_parts = []
            for j, w2 in enumerate(chunk):
                clean = w2["word"].upper()
                if j == idx:
                    text_parts.append(r"{\c&H00D7FF&}" + clean + r"{\c&HFFFFFF&}")
                else:
                    text_parts.append(clean)
            text = " ".join(text_parts)
            lines.append(
                f"Dialogue: 0,{_ts(w['start'])},{_ts(w['end'])},Default,,0,0,0,,{text}"
            )

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def burn_captions(video_path: str, ass_path: str, out_path: str):
    # ffmpeg's subtitles filter needs forward slashes and an escaped colon on Windows
    escaped = ass_path.replace("\\", "/").replace(":", r"\:")
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", f"subtitles={escaped}",
        *_video_encode_args(),
        "-c:a", "copy",
        out_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def add_captions_to_clip(video_path: str, all_words: list[dict], clip_start: float, clip_end: float, out_path: str, temp_dir: str = "temp"):
    os.makedirs(temp_dir, exist_ok=True)
    words = words_in_range(all_words, clip_start, clip_end)
    ass_path = os.path.join(temp_dir, f"captions_{clip_start:.0f}.ass")
    build_ass(words, ass_path)
    burn_captions(video_path, ass_path, out_path)
    os.remove(ass_path)
