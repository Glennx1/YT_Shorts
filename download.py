"""
download.py — pulls a YouTube video down locally with yt-dlp.

We grab the best mp4 up to 1080p (no point going higher, we're cropping
to vertical anyway) plus a separate audio-only track is NOT needed —
we keep audio muxed in since faster-whisper reads straight from the
video file via ffmpeg internally.
"""

import subprocess
import json
import os
import re


def extract_youtube_id(url: str) -> str | None:
    patterns = [
        r'(?:v=|\/v\/|embed\/|shorts\/|youtu\.be\/|\/embed\/|\/shorts\/)([a-zA-Z0-9_-]{11})',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def download_video(url: str, out_dir: str = "temp") -> dict:
    """
    Downloads the video and returns metadata:
    {
        "id": "...",
        "title": "...",
        "filepath": "temp/<id>.mp4",
    }
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1. Try to extract video ID directly from the URL to check cache offline first
    video_id = extract_youtube_id(url)
    if video_id:
        filepath = os.path.join(out_dir, f"{video_id}.mp4")
        meta_filepath = os.path.join(out_dir, f"{video_id}.json")
        if os.path.exists(filepath) and os.path.exists(meta_filepath):
            try:
                with open(meta_filepath, "r", encoding="utf-8") as f:
                    cached_meta = json.load(f)
                if "id" in cached_meta and "title" in cached_meta:
                    return {
                        "id": cached_meta["id"],
                        "title": cached_meta["title"],
                        "filepath": filepath,
                    }
            except Exception:
                pass  # Fall back to yt-dlp if parsing cache fails

    # 2. Get metadata via yt-dlp (hits network)
    meta_cmd = [
        "yt-dlp",
        "--dump-json",
        "--no-playlist",
        url,
    ]
    meta_raw = subprocess.check_output(meta_cmd)
    meta = json.loads(meta_raw)
    video_id = meta["id"]
    title = meta.get("title", video_id)

    out_template = os.path.join(out_dir, f"{video_id}.%(ext)s")
    filepath = os.path.join(out_dir, f"{video_id}.mp4")
    meta_filepath = os.path.join(out_dir, f"{video_id}.json")

    # 3. Download if file doesn't exist
    if not os.path.exists(filepath):
        dl_cmd = [
            "yt-dlp",
            "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]",
            "--merge-output-format", "mp4",
            "--no-playlist",
            "-o", out_template,
            url,
        ]
        subprocess.run(dl_cmd, check=True)

    # 4. Save metadata to JSON cache
    try:
        with open(meta_filepath, "w", encoding="utf-8") as f:
            json.dump({"id": video_id, "title": title}, f, indent=2)
    except Exception:
        pass

    return {
        "id": video_id,
        "title": title,
        "filepath": filepath,
    }


if __name__ == "__main__":
    import sys
    result = download_video(sys.argv[1])
    print(json.dumps(result, indent=2))
