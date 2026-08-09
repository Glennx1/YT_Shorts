"""
reframe.py — turns a landscape clip into a 9:16 vertical clip.

Uses a static crop: samples faces across the whole clip once, then
picks a single fixed crop position that keeps everyone visible for
the entire clip. No panning, so no lag/tracking bugs — trades off
"smart camera work" for reliability, which is the right call for
content where multiple people are already in frame together (like a
car conversation) rather than a single speaker moving around.

Runs fine on CPU — mediapipe's short-range face detector is light.
"""

import cv2
import subprocess
import json
import os

OUT_W, OUT_H = 1080, 1920  # standard vertical short resolution
SAMPLE_EVERY_SEC = 1.0  # only need a handful of samples across the clip, not many

USE_QSV = False  # set True to offload encoding to the Arc iGPU (native Windows only,
                  # not WSL2 — QSV isn't passed through to WSL2). Needs an ffmpeg
                  # build with QSV support (the standard Windows ffmpeg builds have it).


def _video_encode_args() -> list[str]:
    if USE_QSV:
        return ["-c:v", "h264_qsv", "-preset", "fast", "-global_quality", "20"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]


def ffprobe_dims(filepath: str) -> tuple[int, int]:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        filepath,
    ]
    info = json.loads(subprocess.check_output(cmd))
    stream = info["streams"][0]
    return stream["width"], stream["height"]


def cut_clip(source: str, start: float, end: float, out_path: str):
    """Frame-accurate cut by re-encoding (fast enough for short clips)."""
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", source,
        "-t", str(duration),
        *_video_encode_args(),
        "-c:a", "aac",
        out_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def find_static_crop_x(clip_path: str, crop_w: int, src_w: int) -> int:
    """
    Samples faces across the whole clip and returns a single crop x
    position (in source pixels) that best keeps every detected face
    in frame for the entire clip.

    Approach: collect every detected face's x-center across all
    sampled frames, take the min and max, and center the crop on the
    midpoint of that range. If the spread is wider than the crop
    width (can't fit everyone), it just centers on the midpoint and
    accepts some cropping at the edges — still better than chasing a
    single face around.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cascade_path = os.path.join(script_dir, 'haarcascade_frontalface_default.xml')
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920
    frame_interval = max(1, int(fps * SAMPLE_EVERY_SEC))

    all_x_centers = []  # normalized 0-1, one entry per detected face per sampled frame
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            for (x, y, w, h) in faces:
                all_x_centers.append((x + w / 2) / frame_width)
        frame_idx += 1

    cap.release()

    max_x = max(0, src_w - crop_w)
    if not all_x_centers:
        return max_x // 2  # no faces found anywhere — just center

    midpoint = (min(all_x_centers) + max(all_x_centers)) / 2
    px = int(midpoint * src_w - crop_w / 2)
    return max(0, min(max_x, px))


def reframe_clip(source: str, start: float, end: float, out_path: str, temp_dir: str = "temp"):
    os.makedirs(temp_dir, exist_ok=True)
    raw_clip = os.path.join(temp_dir, f"raw_{start:.0f}_{end:.0f}.mp4")
    cut_clip(source, start, end, raw_clip)

    src_w, src_h = ffprobe_dims(raw_clip)
    crop_w = int(src_h * OUT_W / OUT_H)  # width needed for 9:16 given full source height
    crop_w = min(crop_w, src_w)

    crop_x = find_static_crop_x(raw_clip, crop_w, src_w)

    filter_str = f"crop=w={crop_w}:h={src_h}:x={crop_x}:y=0,scale={OUT_W}:{OUT_H}"

    cmd = [
        "ffmpeg", "-y",
        "-i", raw_clip,
        "-vf", filter_str,
        *_video_encode_args(),
        "-c:a", "aac",
        out_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)

    os.remove(raw_clip)


if __name__ == "__main__":
    import sys
    reframe_clip(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])

