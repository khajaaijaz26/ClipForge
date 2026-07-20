"""
Audio transcription using OpenAI Whisper.
Converts speech in video/audio files to timestamped text segments.
"""

import whisper


def transcribe_video(video_path: str, model_size: str = "base") -> list:
    """
    Transcribe speech in a video file using Whisper.

    Args:
        video_path: Path to the video file
        model_size: Whisper model size -- tiny, base, small, medium, large

    Returns:
        List of segments: [{text, start, end}, ...]
        where start/end are times in seconds (float)
    """
    model = whisper.load_model(model_size)

    result = model.transcribe(
        video_path,
        verbose=False,
        word_timestamps=False,
    )

    segments = []
    for seg in result.get("segments", []):
        text = seg.get("text", "").strip()
        if text:
            segments.append({
                "text": text,
                "start": float(seg.get("start", 0)),
                "end": float(seg.get("end", 0)),
            })

    return segments


def format_transcript_for_ai(segments: list) -> str:
    """
    Convert segments list to a readable transcript string with timestamps.

    Returns:
        Multi-line string like:
        [00:05] Hello and welcome to the show.
    """
    lines = []
    for seg in segments:
        start = seg["start"]
        mm = int(start // 60)
        ss = int(start % 60)
        lines.append(f"[{mm:02d}:{ss:02d}] {seg['text']}")
    return "\n".join(lines)
