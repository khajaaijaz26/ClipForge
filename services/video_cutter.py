"""
Video cutting and resizing using FFmpeg.
Cuts clips from source video and applies aspect ratio transforms.
"""

import os
import re

import ffmpeg


ASPECT_RATIOS = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1":  (1080, 1080),
}


def cut_clips(
    video_path: str,
    clips: list,
    output_dir: str,
    aspect_ratio: str = "9:16",
    video_bitrate: str = "2000k",
    audio_bitrate: str = "128k",
) -> list:
    """
    Cut and resize video clips using FFmpeg.

    Args:
        video_path: Path to the source video file
        clips: List of clip dicts [{title, start_time, end_time, ...}, ...]
        output_dir: Directory to write output MP4 files
        aspect_ratio: One of "9:16", "16:9", "1:1"
        video_bitrate: FFmpeg video bitrate
        audio_bitrate: FFmpeg audio bitrate

    Returns:
        The input clips list with added fields: filename, file_size, actual_duration
    """
    os.makedirs(output_dir, exist_ok=True)

    if aspect_ratio not in ASPECT_RATIOS:
        aspect_ratio = "9:16"

    target_w, target_h = ASPECT_RATIOS[aspect_ratio]
    results = []

    for i, clip in enumerate(clips):
        start = float(clip["start_time"])
        end = float(clip["end_time"])
        duration = end - start

        if duration <= 0:
            continue

        safe_title = _safe_filename(clip.get("title", f"clip_{i+1}"))
        filename = f"clip_{i+1:02d}_{safe_title}.mp4"
        output_path = os.path.join(output_dir, filename)

        try:
            _cut_and_resize(
                video_path=video_path,
                output_path=output_path,
                start=start,
                duration=duration,
                target_w=target_w,
                target_h=target_h,
                video_bitrate=video_bitrate,
                audio_bitrate=audio_bitrate,
            )

            file_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0

            result = dict(clip)
            result["filename"] = filename
            result["file_size"] = file_size
            result["file_size_mb"] = round(file_size / (1024 * 1024), 1)
            result["actual_duration"] = round(duration, 1)
            results.append(result)

        except Exception as e:
            result = dict(clip)
            result["filename"] = None
            result["error"] = str(e)
            results.append(result)

    return results


def _cut_and_resize(
    video_path: str,
    output_path: str,
    start: float,
    duration: float,
    target_w: int,
    target_h: int,
    video_bitrate: str,
    audio_bitrate: str,
):
    probe = ffmpeg.probe(video_path)
    video_stream = next(
        (s for s in probe["streams"] if s["codec_type"] == "video"), None
    )
    if video_stream is None:
        raise ValueError("No video stream found in source file")

    src_w = int(video_stream["width"])
    src_h = int(video_stream["height"])

    stream = ffmpeg.input(video_path, ss=start, t=duration)
    video = stream.video
    audio = stream.audio

    video = _apply_aspect_ratio_filter(video, src_w, src_h, target_w, target_h)

    output = ffmpeg.output(
        video,
        audio,
        output_path,
        vcodec="libx264",
        acodec="aac",
        video_bitrate=video_bitrate,
        audio_bitrate=audio_bitrate,
        preset="fast",
        movflags="+faststart",
        y=None,
    )

    ffmpeg.run(output, quiet=True)


def _apply_aspect_ratio_filter(video, src_w: int, src_h: int, target_w: int, target_h: int):
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h

    if abs(target_ratio - src_ratio) < 0.01:
        return video.filter("scale", target_w, target_h)

    if src_ratio > target_ratio:
        crop_h = src_h
        crop_w = int(src_h * target_ratio)
        x_offset = (src_w - crop_w) // 2
        y_offset = 0
    else:
        crop_w = src_w
        crop_h = int(src_w / target_ratio)
        x_offset = 0
        y_offset = (src_h - crop_h) // 2

    return (
        video
        .filter("crop", crop_w, crop_h, x_offset, y_offset)
        .filter("scale", target_w, target_h)
    )


def _safe_filename(name: str, max_len: int = 40) -> str:
    safe = re.sub(r"[^\w\s-]", "", name)
    safe = re.sub(r"[\s]+", "_", safe.strip())
    return safe[:max_len].rstrip("_") or "clip"
