"""
pipeline.py — run the whole thing end to end.

Usage:
    python pipeline.py "https://youtube.com/watch?v=..."
    python pipeline.py "https://youtube.com/watch?v=..." --notes "focus on the funny reactions"

Output:
    output/<video_id>/clip_1.mp4, clip_2.mp4, ... plus a manifest.json
    with titles/reasons for each clip.
"""

import argparse
import json
import os
import sys

# Prepend the virtual environment's Scripts folder to PATH so subprocesses can find yt-dlp, ffmpeg, etc.
venv_bin_dir = os.path.dirname(sys.executable)
os.environ["PATH"] = venv_bin_dir + os.pathsep + os.environ.get("PATH", "")

from dotenv import load_dotenv
load_dotenv()

from download import download_video
from transcribe import transcribe, words_to_transcript_text
from highlight import find_highlights
from reframe import reframe_clip
from captions import add_captions_to_clip



def run(url: str, notes: str = ""):
    print("-> Downloading video...")
    meta = download_video(url)
    video_id = meta["id"]
    filepath = meta["filepath"]
    print(f"  {meta['title']}")

    out_dir = os.path.join("output", video_id)
    temp_dir = os.path.join("temp", video_id)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    print("-> Transcribing (this is the slow part on CPU, grab a coffee)...")
    words = transcribe(filepath, cache_path=os.path.join(temp_dir, "transcript.json"))
    print(f"  {len(words)} words transcribed")

    print("-> Finding highlight-worthy segments with Gemini...")
    transcript_text = words_to_transcript_text(words)
    clips = find_highlights(transcript_text, extra_instructions=notes)
    print(f"  {len(clips)} candidate clips found")

    manifest = []
    for i, clip in enumerate(clips, start=1):
        print(f"-> Building clip {i}/{len(clips)}: {clip['title']}")
        start, end = clip["start"], clip["end"]

        reframed_path = os.path.join(temp_dir, f"reframed_{i}.mp4")
        final_path = os.path.join(out_dir, f"clip_{i}.mp4")

        reframe_clip(filepath, start, end, reframed_path, temp_dir=temp_dir)
        add_captions_to_clip(reframed_path, words, start, end, final_path, temp_dir=temp_dir)
        os.remove(reframed_path)

        manifest.append({
            "file": f"clip_{i}.mp4",
            "title": clip["title"],
            "reason": clip["reason"],
            "start": start,
            "end": end,
        })
        print(f"  [OK] saved to {final_path}")

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone. {len(manifest)} clips in {out_dir}/")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--notes", default="", help="Extra guidance for what kind of moments to look for")
    args = parser.parse_args()

    run(args.url, notes=args.notes)
