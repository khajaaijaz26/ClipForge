"""
Video downloader using yt-dlp.
Supports YouTube and 1000+ other sites.
"""

import os
import yt_dlp


def download_video(url: str, output_dir: str, progress_callback=None) -> str:
    """
    Download a video from a URL using yt-dlp.

    Args:
        url: The video URL (YouTube, etc.)
        output_dir: Directory to save the downloaded video
        progress_callback: Optional callable(percent: float) for progress updates

    Returns:
        Absolute path to the downloaded video file
    """
    os.makedirs(output_dir, exist_ok=True)

    downloaded_path = {"value": None}

    def ydl_progress_hook(d):
        if d["status"] == "downloading" and progress_callback:
            total = d.get("total_bytes") or d.get("total_bytes_estimate", 0)
            downloaded = d.get("downloaded_bytes", 0)
            if total > 0:
                progress_callback(downloaded / total * 100)
        elif d["status"] == "finished":
            downloaded_path["value"] = d["filename"]

    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": os.path.join(output_dir, "%(title)s.%(ext)s"),
        "merge_output_format": "mp4",
        "progress_hooks": [ydl_progress_hook],
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if downloaded_path["value"] is None:
            filename = ydl.prepare_filename(info)
            base = os.path.splitext(filename)[0]
            for ext in ["mp4", "mkv", "webm", "avi"]:
                candidate = f"{base}.{ext}"
                if os.path.exists(candidate):
                    downloaded_path["value"] = candidate
                    break
            if downloaded_path["value"] is None:
                downloaded_path["value"] = filename

    path = downloaded_path["value"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Download completed but file not found: {path}")

    return os.path.abspath(path)


def get_video_info(url: str) -> dict:
    """
    Fetch video metadata without downloading.

    Returns:
        dict with keys: title, duration (seconds), thumbnail, uploader
    """
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        return {
            "title": info.get("title", "Unknown"),
            "duration": info.get("duration", 0),
            "thumbnail": info.get("thumbnail", ""),
            "uploader": info.get("uploader", "Unknown"),
        }
