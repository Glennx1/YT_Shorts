# yt-shorts

A personal, local, free pipeline that turns a YouTube video into vertical
short clips with face-tracking crop and auto-generated captions — the
core of what OpusClip/Ssemble do.

Pipeline: **download → transcribe → find highlights (Claude) → face-track
crop to 9:16 → burn in captions**

Runs entirely on your machine (CPU is fine, no GPU needed). The only
recurring cost is the Claude API call that picks highlight segments —
a few cents per video, since it's one call on plain text.

## 1. Install prerequisites

**ffmpeg** (required, does all the video work). On Windows, grab a
build from https://www.gyan.dev/ffmpeg/builds/ (the "full" build —
it's the one with QSV support baked in) and add it to your PATH.

**Python 3.10+** and the packages:
```powershell
cd yt-shorts
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 1b. Using your Arc iGPU (optional, but worth doing)

Your ThinkPad's Core Ultra 7 255H has an Arc 140T iGPU. Two separate
things can use it — set them both up on native Windows (skip WSL2,
see note below):

**Faster encoding (QSV) — do this one, it's easy:**
1. Make sure your Intel graphics driver is current (Windows Update,
   or grab it straight from Intel's site).
2. Use the ffmpeg build above (has QSV compiled in).
3. In `reframe.py` and `captions.py`, set `USE_QSV = True` at the top
   of each file.

That's it — this alone should meaningfully cut down the time spent
cropping/encoding/burning captions on each clip.

**Faster transcription (OpenVINO) — more setup, bigger win:**
`faster-whisper` (the default) can only use CPU or NVIDIA CUDA — it
literally cannot see the Arc GPU. To use it for transcription, switch
to the OpenVINO backend instead:
1. `pip install "optimum-intel[openvino]" librosa transformers` (uncomment
   those lines in `requirements.txt` first)
2. In `transcribe.py`, set `BACKEND = "openvino"`.
3. First run will convert the Whisper model to OpenVINO's format and
   cache it in `ov_models/` — expect that one-time step to take a
   minute or two, then it's fast on every run after.

**Why not WSL2:** QSV hardware encoding is not available inside WSL2
at all (Intel's media stack doesn't pass through, only GPU compute
does) — you'd lose the ffmpeg speedup entirely. OpenVINO GPU inference
*does* work in WSL2, but it also works natively on Windows with no
downside, so there's no reason to add WSL2 into the mix here. Stay
native.

## 2. Set your Anthropic API key

Get a key from https://console.anthropic.com, then:
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```
(add that line to your `~/.zshrc` or `~/.bashrc` so you don't have to redo it every session)

## 3. Run it

```bash
python pipeline.py "https://youtube.com/watch?v=VIDEO_ID"
```

Optionally steer what it looks for:
```bash
python pipeline.py "https://youtube.com/watch?v=VIDEO_ID" \
  --notes "focus on funny banter and reactions, skip slow parts"
```

First run on a video will be slow (transcription is the bottleneck on
CPU — expect roughly 0.3-0.5x realtime with the "small" model, so a
20 min video takes maybe 8-10 min to transcribe). Transcripts are
cached in `temp/<video_id>/transcript.json`, so re-running the same
video (e.g. to tweak `--notes`) skips straight to the highlight step.

## Output

```
output/<video_id>/
├── clip_1.mp4
├── clip_2.mp4
├── ...
└── manifest.json   # titles + why each clip was picked
```

Each clip is 1080x1920, captioned, cropped to follow whoever's face is
most prominent in frame.

## Tuning

- **`transcribe.py` → `MODEL_SIZE`**: `"base"` is faster/less accurate,
  `"medium"` is slower/more accurate. `"small"` is the default sweet spot for CPU.
- **`reframe.py` → `SMOOTHING_ALPHA`**: lower = smoother/slower camera pan,
  higher = snappier but more jittery.
- **`captions.py` → `WORDS_PER_LINE`, `FONT_SIZE`, `FONT_NAME`**: caption look.
- **`highlight.py` → `SYSTEM_PROMPT`**: change what "good clip" means —
  e.g. bias toward jokes vs. bias toward insights, adjust ideal clip length, etc.

## Known limitations (v1, personal-use scope)

- Single face tracking only — for genuine multi-person split-screen
  (e.g. two people talking back and forth, like a podcast/car clip),
  it currently follows the largest face rather than switching between
  speakers. Good next upgrade if that's your main use case.
- No scene-cut detection — if the source video has hard cuts inside a
  clip, the crop won't "reset," it'll just smoothly (and wrongly) pan
  from the old face position toward the new one for a moment.
- yt-dlp downloading YouTube videos technically isn't sanctioned by
  YouTube's ToS. Fine for personal use on your own footage/content you
  have rights to use; don't turn this into a public-facing product
  without dealing with that properly.
