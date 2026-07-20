"""
AI-powered clip selection using Claude.
Analyzes the transcript and picks the most viral-worthy moments.
"""

import json
import os
import re

import anthropic

from services.transcriber import format_transcript_for_ai


def select_clips(segments: list, num_clips: int = 5, clip_duration: int = 60) -> list:
    """
    Use Claude to analyze the transcript and select the best clips.

    Args:
        segments: List of transcript segments [{text, start, end}, ...]
        num_clips: How many clips to select
        clip_duration: Target duration for each clip in seconds

    Returns:
        List of clips sorted by virality score (highest first):
        [{title, start_time, end_time, virality_score, hook, reason}, ...]
    """
    if not segments:
        raise ValueError("No transcript segments provided")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set in environment")

    transcript = format_transcript_for_ai(segments)
    total_duration = segments[-1]["end"] if segments else 0

    prompt = f"""You are an expert viral content strategist analyzing a video transcript to find the best clip moments.

VIDEO TRANSCRIPT (with timestamps in [MM:SS] format):
{transcript}

TASK:
Identify exactly {num_clips} clips from this transcript that have the highest viral potential.

REQUIREMENTS FOR EACH CLIP:
- Each clip should be approximately {clip_duration} seconds long (range: {max(15, clip_duration - 20)} to {clip_duration + 30} seconds)
- Must contain a strong opening hook (attention-grabbing first 3-5 seconds)
- Should be self-contained (makes sense without watching the rest of the video)
- Should have high information density, emotional impact, or entertainment value
- Clips should NOT overlap with each other

VIRALITY CRITERIA (score 0-100):
- 90-100: Exceptional hook, highly emotional/surprising, immediately shareable
- 70-89: Strong value, clear message, engaging throughout
- 50-69: Good content but hook or pacing could be stronger
- Below 50: Skip -- not worth including

RESPOND WITH VALID JSON ONLY (no markdown, no explanation outside the JSON):
{{
  "clips": [
    {{
      "title": "Short catchy title for the clip (max 60 chars)",
      "start_time": <start time in seconds as a number>,
      "end_time": <end time in seconds as a number>,
      "virality_score": <integer 0-100>,
      "hook": "The exact opening sentence or phrase that grabs attention",
      "reason": "1-2 sentences explaining why this clip will perform well on social media"
    }}
  ]
}}

Return exactly {num_clips} clips, sorted by virality_score descending."""

    client = anthropic.Anthropic(api_key=api_key)

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = message.content[0].text.strip()

    # Strip markdown code fences if present
    response_text = re.sub(r"^```(?:json)?\s*", "", response_text)
    response_text = re.sub(r"\s*```$", "", response_text)

    data = json.loads(response_text)
    clips = data.get("clips", [])

    # Validate and clamp clip boundaries
    for clip in clips:
        clip["start_time"] = max(0.0, float(clip["start_time"]))
        clip["end_time"] = min(
            float(clip["end_time"]),
            total_duration if total_duration > 0 else float(clip["end_time"])
        )
        clip["virality_score"] = int(clip.get("virality_score", 50))
        if clip["end_time"] - clip["start_time"] < 10:
            clip["end_time"] = clip["start_time"] + clip_duration

    clips.sort(key=lambda c: c.get("virality_score", 0), reverse=True)
    return clips
