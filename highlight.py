"""
highlight.py — asks Gemini to pick the best short-form segments from
a full transcript.

Needs GEMINI_API_KEY set in your environment (or a .env file, see
README). Completely free on Gemini's developer tier!
"""

import json
import os
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash"

SYSTEM_PROMPT = """You are an expert short-form video editor who finds the \
most clip-worthy moments in long-form video transcripts, the way a producer \
for MrBeast, Opus Clip, or a viral clips channel would.

You will be given a timestamped transcript. Find the best candidate clips \
for standalone YouTube Shorts / TikTok / Reels.

A good clip:
- Is 20-90 seconds long
- Works with ZERO prior context — a viewer who has never seen the source \
video should immediately understand what's happening
- Has a hook in the first 1-3 seconds (a bold statement, a question, a \
reaction, something surprising)
- Contains a complete thought/story/joke/exchange — not a fragment cut \
off mid-sentence
- Has an actual payoff: a laugh, a punchline, a surprising reveal, a \
strong opinion, a roast, a moment of genuine emotion

Return ONLY valid JSON, no markdown fences, no preamble. Format:
{
  "clips": [
    {
      "start": 123.4,
      "end": 178.9,
      "title": "short punchy title for the clip, under 8 words",
      "reason": "one sentence on why this works as a standalone short"
    }
  ]
}

Pick the 3-6 strongest candidates. Prefer fewer great clips over many \
mediocre ones. Timestamps must be numbers in seconds, matching the \
[Xs] markers in the transcript."""


def find_highlights(transcript_text: str, extra_instructions: str = "") -> list[dict]:
    # client reads GEMINI_API_KEY from env automatically
    client = genai.Client()

    user_prompt = transcript_text
    if extra_instructions:
        user_prompt = f"Additional instructions from the creator: {extra_instructions}\n\n{transcript_text}"

    response = client.models.generate_content(
        model=MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
        ),
    )

    text = response.text.strip()
    data = json.loads(text)
    return data["clips"]


if __name__ == "__main__":
    import sys
    with open(sys.argv[1]) as f:
        transcript_text = f.read()
    clips = find_highlights(transcript_text)
    print(json.dumps(clips, indent=2))
