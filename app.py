"""
ClipForge Pro -- AI Video Clipper
Main Flask application entry point.
"""

import os
import shutil
import threading
import uuid
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")

# ── Config ─────────────────────────────────────────────────────────────────
UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", "uploads")
OUTPUT_FOLDER = os.environ.get("OUTPUT_CLIPS_FOLDER", "outputs")
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_SIZE_MB", 500))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")
PORT = int(os.environ.get("FLASK_PORT", 5000))
DEBUG = os.environ.get("FLASK_DEBUG", "True").lower() == "true"

ALLOWED_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm", "m4v"}

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# ── In-memory job store ────────────────────────────────────────────────────
jobs: dict = {}
jobs_lock = threading.Lock()


def _update_job(job_id: str, **kwargs):
    with jobs_lock:
        jobs[job_id].update(kwargs)


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/preview", methods=["POST"])
def preview():
    data = request.get_json(force=True)
    url = (data or {}).get("url", "").strip()
    if not url:
        return jsonify({"error": "URL is required"}), 400

    try:
        from services.downloader import get_video_info
        info = get_video_info(url)
        return jsonify(info)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/process", methods=["POST"])
def process():
    job_id = str(uuid.uuid4())

    if request.content_type and "multipart" in request.content_type:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400
        f = request.files["file"]
        if not f.filename:
            return jsonify({"error": "Empty filename"}), 400
        ext = f.filename.rsplit(".", 1)[-1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({"error": f"Unsupported file type: .{ext}"}), 400

        upload_dir = os.path.join(UPLOAD_FOLDER, job_id)
        os.makedirs(upload_dir, exist_ok=True)
        safe_name = secure_filename(f.filename)
        video_path = os.path.join(upload_dir, safe_name)
        f.save(video_path)
        video_path = os.path.abspath(video_path)
        url = None

        num_clips = int(request.form.get("num_clips", 5))
        clip_duration = int(request.form.get("clip_duration", 60))
        aspect_ratio = request.form.get("aspect_ratio", "9:16")
    else:
        data = request.get_json(force=True) or {}
        url = data.get("url", "").strip()
        if not url:
            return jsonify({"error": "URL or file is required"}), 400
        video_path = None

        num_clips = int(data.get("num_clips", 5))
        clip_duration = int(data.get("clip_duration", 60))
        aspect_ratio = data.get("aspect_ratio", "9:16")

    num_clips = max(1, min(num_clips, 10))
    clip_duration = max(15, min(clip_duration, 300))
    if aspect_ratio not in ("9:16", "16:9", "1:1"):
        aspect_ratio = "9:16"

    with jobs_lock:
        jobs[job_id] = {
            "status": "pending",
            "progress": 0,
            "step": "Starting...",
            "clips": [],
            "error": None,
        }

    thread = threading.Thread(
        target=_run_pipeline,
        args=(job_id, url, video_path, num_clips, clip_duration, aspect_ratio),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/api/download/<job_id>/<filename>")
def download(job_id: str, filename: str):
    safe_name = secure_filename(filename)
    file_path = os.path.abspath(os.path.join(OUTPUT_FOLDER, job_id, safe_name))

    allowed_prefix = os.path.abspath(OUTPUT_FOLDER)
    if not file_path.startswith(allowed_prefix + os.sep):
        return jsonify({"error": "Access denied"}), 403

    if not os.path.exists(file_path):
        return jsonify({"error": "File not found"}), 404

    return send_file(file_path, as_attachment=True, download_name=safe_name)


# ── Pipeline ───────────────────────────────────────────────────────────────

def _run_pipeline(
    job_id: str,
    url,
    video_path,
    num_clips: int,
    clip_duration: int,
    aspect_ratio: str,
):
    upload_dir = os.path.join(UPLOAD_FOLDER, job_id)
    output_dir = os.path.join(OUTPUT_FOLDER, job_id)
    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    try:
        # Step 1: Download
        if url:
            _update_job(job_id, status="downloading", progress=5, step="Downloading video...")

            def dl_progress(pct):
                _update_job(job_id, progress=5 + int(pct * 0.20))

            from services.downloader import download_video
            video_path = download_video(url, upload_dir, progress_callback=dl_progress)

        _update_job(job_id, progress=25, step="Video ready")

        # Step 2: Transcribe
        _update_job(job_id, status="transcribing", progress=30,
                    step="Transcribing audio with Whisper AI...")

        from services.transcriber import transcribe_video
        segments = transcribe_video(video_path, model_size=WHISPER_MODEL)

        if not segments:
            raise ValueError(
                "No speech detected in video. "
                "ClipForge works best with spoken-word content (podcasts, talks, tutorials)."
            )

        _update_job(job_id, progress=60, step="Transcription complete")

        # Step 3: AI clip selection
        _update_job(job_id, status="selecting", progress=63,
                    step="Claude AI is selecting the best clips...")

        from services.clip_selector import select_clips
        clips = select_clips(segments, num_clips=num_clips, clip_duration=clip_duration)

        if not clips:
            raise ValueError("AI could not identify any strong clips in this video.")

        _update_job(job_id, progress=70, step=f"Selected {len(clips)} clips -- cutting video...")

        # Step 4: Cut clips
        _update_job(job_id, status="cutting")

        from services.video_cutter import cut_clips

        result_clips = []
        for idx, clip in enumerate(clips, start=1):
            pct = 70 + int((idx - 1) / len(clips) * 25)
            _update_job(job_id, progress=pct, step=f"Cutting clip {idx}/{len(clips)}...")
            cut = cut_clips(video_path, [clip], output_dir, aspect_ratio)
            if cut:
                result_clips.extend(cut)

        _update_job(
            job_id,
            status="complete",
            progress=100,
            step="Done!",
            clips=result_clips,
        )

    except Exception as e:
        _update_job(
            job_id,
            status="error",
            progress=0,
            step="Failed",
            error=str(e),
        )
    finally:
        try:
            if os.path.isdir(upload_dir):
                shutil.rmtree(upload_dir)
        except Exception:
            pass


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    Path(UPLOAD_FOLDER).mkdir(exist_ok=True)
    Path(OUTPUT_FOLDER).mkdir(exist_ok=True)

    print("=" * 50)
    print("  ClipForge Pro -- AI Video Clipper")
    print(f"  Running on: http://localhost:{PORT}")
    print("=" * 50)

    app.run(host="0.0.0.0", port=PORT, debug=DEBUG, threaded=True)
