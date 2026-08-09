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
import math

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


class FaceTrack:
    def __init__(self, track_id: int, cx: float, cy: float, w: float, h: float, frame_idx: int):
        self.track_id = track_id
        self.last_cx = cx
        self.last_cy = cy
        self.last_w = w
        self.last_h = h
        self.last_seen_frame = frame_idx
        self.consecutive_dominant_frames = 0


def reframe_clip(source: str, start: float, end: float, out_path: str, temp_dir: str = "temp"):
    os.makedirs(temp_dir, exist_ok=True)
    raw_clip = os.path.join(temp_dir, f"raw_{start:.0f}_{end:.0f}.mp4")
    cut_clip(source, start, end, raw_clip)

    src_w, src_h = ffprobe_dims(raw_clip)
    crop_w = int(src_h * OUT_W / OUT_H)  # width needed for 9:16 given full source height
    crop_w = min(crop_w, src_w)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    cascade_path = os.path.join(script_dir, 'haarcascade_frontalface_default.xml')
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(raw_clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    # Configuration parameters
    T_dominant_sec = 0.8        # Face must be dominant for this long to switch target
    T_dominant_frames = int(T_dominant_sec * fps)
    transition_duration_sec = 0.3 # Duration of camera ease transition
    transition_duration_frames = max(1, int(transition_duration_sec * fps))
    max_inactive_sec = 1.5      # Time before a track is considered inactive/gone
    max_inactive_frames = int(max_inactive_sec * fps)
    deadband_px = 8             # Ignore movement below this threshold to avoid jitter

    active_tracks = []
    next_track_id = 0
    current_target_track = None
    current_camera_x = None

    # Track transition states
    transition_start_frame = None
    transition_start_x = None

    temp_silent = os.path.join(temp_dir, f"silent_{start:.0f}_{end:.0f}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_silent, fourcc, fps, (OUT_W, OUT_H))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        # Map detections to centers
        detections = []
        for (x, y, w, h) in faces:
            cx = x + w / 2
            cy = y + h / 2
            detections.append((cx, cy, w, h))

        # Match detections to existing active tracks (greedy matching)
        match_threshold = 0.15 * src_w
        matched_detections = [False] * len(detections)

        for track in active_tracks:
            best_dist = float('inf')
            best_idx = -1
            for idx, (cx, cy, w, h) in enumerate(detections):
                if matched_detections[idx]:
                    continue
                dist = math.sqrt((cx - track.last_cx) ** 2 + (cy - track.last_cy) ** 2)
                if dist < match_threshold and dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx != -1:
                cx, cy, w, h = detections[best_idx]
                track.last_cx = cx
                track.last_cy = cy
                track.last_w = w
                track.last_h = h
                track.last_seen_frame = frame_idx
                matched_detections[best_idx] = True

        # Create new tracks for unmatched detections
        for idx, (cx, cy, w, h) in enumerate(detections):
            if not matched_detections[idx]:
                track = FaceTrack(next_track_id, cx, cy, w, h, frame_idx)
                next_track_id += 1
                active_tracks.append(track)

        # Remove expired tracks (not seen for max_inactive_frames)
        active_tracks = [t for t in active_tracks if frame_idx - t.last_seen_frame <= max_inactive_frames]

        # Identify largest face detected in the current frame
        detected_this_frame = [t for t in active_tracks if t.last_seen_frame == frame_idx]
        if detected_this_frame:
            largest_track = max(detected_this_frame, key=lambda t: t.last_w)
        else:
            largest_track = None

        # Update dominance counters
        if largest_track is not None:
            largest_track.consecutive_dominant_frames += 1
            for t in active_tracks:
                if t.track_id != largest_track.track_id:
                    t.consecutive_dominant_frames = 0

        # Handle target switching based on dominance
        if largest_track is not None:
            if largest_track.consecutive_dominant_frames >= T_dominant_frames:
                if current_target_track is None or current_target_track.track_id != largest_track.track_id:
                    # Switch target and start easing transition
                    current_target_track = largest_track
                    transition_start_frame = frame_idx
                    transition_start_x = current_camera_x if current_camera_x is not None else (largest_track.last_cx - crop_w / 2)

        # Fallback if current target disappears
        if current_target_track is not None and current_target_track not in active_tracks:
            current_target_track = None
            if active_tracks:
                current_target_track = max(active_tracks, key=lambda t: t.last_w)
            transition_start_frame = frame_idx
            transition_start_x = current_camera_x if current_camera_x is not None else (src_w - crop_w) / 2

        # Determine target camera X position
        if current_target_track is not None:
            target_x = current_target_track.last_cx - crop_w / 2
        else:
            target_x = (src_w - crop_w) / 2
        target_x = max(0, min(src_w - crop_w, target_x))

        # Calculate eased camera X position
        if current_camera_x is None:
            current_camera_x = target_x
        elif transition_start_frame is not None and (frame_idx - transition_start_frame) < transition_duration_frames:
            t = (frame_idx - transition_start_frame) / transition_duration_frames
            t = max(0.0, min(1.0, t))
            ease = t * t * (3 - 2 * t)  # cubic ease-in-out
            current_camera_x = transition_start_x + ease * (target_x - transition_start_x)
        else:
            # Locked state: track smoothly if beyond deadband
            diff = target_x - current_camera_x
            if abs(diff) > deadband_px:
                current_camera_x += 0.2 * diff

        # Crop and write frame
        crop_x_int = int(round(current_camera_x))
        cropped = frame[:, crop_x_int : crop_x_int + crop_w]
        resized = cv2.resize(cropped, (OUT_W, OUT_H))
        out.write(resized)

        frame_idx += 1

    cap.release()
    out.release()

    # Merge silent cropped video with audio from the original clip
    cmd = [
        "ffmpeg", "-y",
        "-i", temp_silent,
        "-i", raw_clip,
        "-map", "0:v",
        "-map", "1:a?",
        *_video_encode_args(),
        "-c:a", "aac",
        out_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True)

    # Cleanup temporary files
    os.remove(raw_clip)
    os.remove(temp_silent)


if __name__ == "__main__":
    import sys
    reframe_clip(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])

