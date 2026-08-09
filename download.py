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

    # Grab metadata first (fast, no download) so we know the video id/title
    # even before the actual download finishes.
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

    return {
        "id": video_id,
        "title": title,
        "filepath": filepath,
    }


if __name__ == "__main__":
    import sys
    result = download_video(sys.argv[1])
    print(json.dumps(result, indent=2))
