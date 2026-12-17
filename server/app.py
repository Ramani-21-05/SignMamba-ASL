"""
SignMamba-ASL Production Web Server
Serves:
  1. Continuous ASL-to-English Translation (RecursiveSignMambaTranslator + T5)
  2. 250-Sign Isolated ASL Recognition (Google GISLR) + Zero-GPU Few-Shot Custom Signs
  3. 26-Letter ASL Fingerspelling (24 static + J/Z motion)
  4. Real-time webcam MJPEG stream, batch video clip upload, English Web Speech TTS, & transcript export.
"""

import os
from pathlib import Path
import sys
import tempfile
import threading
import time

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_file
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))

from SignMamba_ASL.core.pipeline import SignMambaASLPipeline

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 96 * 1024 * 1024  # 96 MB upload cap

_pipeline_lock = threading.Lock()
pipeline: SignMambaASLPipeline = None
camera = None
camera_available = False


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    return response


def get_pipeline() -> SignMambaASLPipeline:
    global pipeline
    if pipeline is None:
        with _pipeline_lock:
            if pipeline is None:
                default_mode = os.environ.get("SIGNMAMBA_ASL_MODE", "isolated")
                enable_t5 = os.environ.get("SIGNMAMBA_ENABLE_T5", "1") != "0"
                print(f"[SignMamba-ASL] Initializing Multi-Mode ASL Pipeline (mode={default_mode}, t5={enable_t5})...")
                pipeline = SignMambaASLPipeline(enable_t5=enable_t5, default_mode=default_mode)
    return pipeline


def get_camera():
    global camera, camera_available
    if camera is None or not camera.isOpened():
        cam = cv2.VideoCapture(0)
        if cam.isOpened():
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cam.set(cv2.CAP_PROP_FPS, 30)
            camera = cam
            camera_available = True
        else:
            cam.release()
            camera = None
            camera_available = False
    return camera


def _render_no_camera_frame() -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (12, 18, 30)
    cv2.putText(frame, "SignMamba-ASL Studio", (175, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (56, 189, 248), 2)
    cv2.putText(frame, "Webcam /dev/video0 unavailable or busy", (135, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (148, 163, 184), 1)
    cv2.putText(frame, "Attach webcam or use Video Clip Analyzer below", (110, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (16, 185, 129), 1)
    return frame


def generate_frames():
    global camera_available
    pipe = get_pipeline()
    cap = get_camera()
    no_cam_frame = None
    while True:
        success, frame = (False, None)
        if cap is not None and cap.isOpened():
            success, frame = cap.read()
        if not success or frame is None:
            camera_available = False
            if no_cam_frame is None:
                no_cam_frame = _render_no_camera_frame()
            ret, buffer = cv2.imencode(".jpg", no_cam_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            time.sleep(0.30)
            cap = get_camera()
            continue

        camera_available = True
        annotated, _ = pipe.process_frame(frame)
        ret, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret:
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    pipe = get_pipeline()
    return jsonify({"status": "ok", "mode": pipe.mode, "camera_available": camera_available, "engines": pipe.get_engine_status()})


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stream_telemetry")
def stream_telemetry():
    pipe = get_pipeline()
    with pipe._lock:
        state = dict(pipe.current_state)
    state["camera_available"] = camera_available
    return jsonify(state)


@app.route("/model_info")
def model_info():
    pipe = get_pipeline()
    return jsonify(
        {
            "mode": pipe.mode,
            "camera_available": camera_available,
            "engines": pipe.get_engine_status(),
            "custom_signs": pipe.isolated.prototype_bank.list_labels(),
        }
    )


@app.route("/reload_models", methods=["POST"])
def reload_models():
    pipe = get_pipeline()
    info = pipe.reload_all_models()
    return jsonify({"status": "success", **info})


@app.route("/mode", methods=["POST"])
def set_mode():
    pipe = get_pipeline()
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "")
    try:
        new_mode = pipe.set_mode(mode)
        return jsonify({"status": "success", "mode": new_mode})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/vocabulary")
def vocabulary():
    pipe = get_pipeline()
    signs_250 = sorted(pipe.isolated.label_to_idx.keys())
    custom_counts = pipe.isolated.prototype_bank.sample_count_map()
    return jsonify(
        {
            "isolated_total": len(signs_250),
            "isolated_signs": signs_250,
            "continuous_vocab_size": len(pipe.continuous.gloss_vocab),
            "fingerspell_letters": sorted(list(pipe.fingerspell.idx_to_char.values())) + ["J", "Z"],
            "custom_signs": pipe.isolated.prototype_bank.list_labels(),
            "summary": pipe.catalog.get_summary(custom_counts=custom_counts),
        }
    )


@app.route("/catalog")
def catalog():
    pipe = get_pipeline()
    q = request.args.get("q", "")
    only_gislr = request.args.get("only_gislr", "0") == "1"
    try:
        limit = max(1, min(int(request.args.get("limit", 300)), 2500))
    except ValueError:
        limit = 300
    custom_counts = pipe.isolated.prototype_bank.sample_count_map()
    return jsonify(pipe.catalog.get_catalog(query=q, only_gislr=only_gislr, custom_counts=custom_counts, limit=limit))


@app.route("/ref_videos/<path:sign>")
def ref_videos(sign):
    pipe = get_pipeline()
    info = pipe.catalog.list_ref_videos(sign)
    norm_key = sign.strip().lower().replace(" ", "_")
    info["custom_samples"] = pipe.isolated.prototype_bank.sample_count_map().get(norm_key, 0)
    return jsonify(info)


@app.route("/ref_video/<path:sign>")
def stream_ref_video(sign):
    pipe = get_pipeline()
    try:
        idx = int(request.args.get("idx", 0))
    except ValueError:
        idx = 0
    allow_dl = request.args.get("offline", "0") != "1"
    try:
        vid_path = pipe.catalog.get_or_fetch_ref_video(sign, idx=idx, allow_download=allow_dl)
    except Exception as exc:
        return jsonify({"status": "error", "message": f"Failed to fetch reference video for '{sign}': {exc}"}), 502
    if vid_path is None or not vid_path.exists():
        return jsonify({"status": "error", "message": f"No reference video found for '{sign}'."}), 404
    return send_file(str(vid_path), mimetype="video/mp4", conditional=True)


@app.route("/practice/start", methods=["POST"])
def practice_start():
    pipe = get_pipeline()
    payload = request.get_json(silent=True) or {}
    target_sign = str(payload.get("target_sign", "")).strip()
    try:
        duration_sec = float(payload.get("duration_sec", 2.2))
    except (TypeError, ValueError):
        duration_sec = 2.2
    try:
        state = pipe.start_practice_capture(target_sign=target_sign, duration_sec=duration_sec)
        return jsonify({"status": "success", "practice": state})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/practice/evaluate", methods=["POST"])
def practice_evaluate():
    pipe = get_pipeline()
    payload = request.get_json(silent=True) or {}
    target_sign = payload.get("target_sign")
    try:
        res = pipe.evaluate_practice_capture(target_sign=target_sign)
        return jsonify({"status": "success", "result": res})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/practice/evaluate_video", methods=["POST"])
def practice_evaluate_video():
    pipe = get_pipeline()
    if "video" not in request.files:
        return jsonify({"status": "error", "message": "Missing multipart 'video' file."}), 400
    f = request.files["video"]
    target_sign = str(request.form.get("target_sign", "")).strip()
    if not f.filename or not target_sign:
        return jsonify({"status": "error", "message": "Both 'video' and 'target_sign' are required."}), 400
    suffix = Path(f.filename).suffix or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            f.save(tmp_path)
        frames, _, _, _ = pipe._extract_video_frames(tmp_path)
        res = pipe.evaluate_practice_capture(target_sign=target_sign, raw_frames=frames)
        return jsonify({"status": "success", "result": res})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route("/practice/calibrate_last", methods=["POST"])
def practice_calibrate_last():
    pipe = get_pipeline()
    payload = request.get_json(silent=True) or {}
    label = payload.get("label")
    try:
        enrolled = pipe.calibrate_last_practice(label=label)
        return jsonify({"status": "success", "enrolled": enrolled, "custom_signs": pipe.isolated.prototype_bank.list_labels()})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/calibrate_from_ref", methods=["POST"])
def calibrate_from_ref():
    pipe = get_pipeline()
    payload = request.get_json(silent=True) or {}
    sign = str(payload.get("sign", "")).strip()
    try:
        max_clips = int(payload.get("max_clips", 3))
    except (TypeError, ValueError):
        max_clips = 3
    if not sign:
        return jsonify({"status": "error", "message": "Sign name is required."}), 400
    try:
        info = pipe.calibrate_sign_from_ref_videos(sign=sign, max_clips=max_clips)
        return jsonify({"status": "success", "calibration": info, "custom_signs": pipe.isolated.prototype_bank.list_labels()})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/fingerspell/action", methods=["POST"])
def fingerspell_action():
    pipe = get_pipeline()
    payload = request.get_json(silent=True) or {}
    action = str(payload.get("action", "")).strip().lower()
    with pipe._lock:
        if action == "space":
            w = pipe.fingerspell.add_space()
        elif action == "backspace":
            w = pipe.fingerspell.backspace()
        elif action == "clear":
            pipe.fingerspell.clear_word()
            w = ""
        elif action == "commit":
            pipe.mode = "fingerspell"
            w = pipe.fingerspell.word_buffer
        else:
            return jsonify({"status": "error", "message": f"Unknown action '{action}'"}), 400
        pipe.current_state["spelled_word"] = w
    if action == "commit":
        entry = pipe.finalize_utterance()
        return jsonify({"status": "success", "word": pipe.fingerspell.word_buffer, "entry": entry})
    return jsonify({"status": "success", "word": w})


@app.route("/reset_buffer", methods=["POST"])
def reset_buffer():
    pipe = get_pipeline()
    pipe.reset_session()
    return jsonify({"status": "success", "message": "Session buffers reset."})


@app.route("/finalize_sentence", methods=["POST"])
def finalize_sentence():
    pipe = get_pipeline()
    entry = pipe.finalize_utterance()
    with pipe._lock:
        state = dict(pipe.current_state)
    return jsonify({"status": "success", "entry": entry, "state": state})


@app.route("/enroll_sign", methods=["POST"])
def enroll_sign():
    pipe = get_pipeline()
    payload = request.get_json(silent=True) or {}
    label = str(payload.get("label", "")).strip()
    display = payload.get("display")
    if not label:
        return jsonify({"status": "error", "message": "Sign label is required."}), 400
    try:
        enrolled = pipe.enroll_current_window(label, display=display)
        return jsonify({"status": "success", "enrolled": enrolled, "custom_signs": pipe.isolated.prototype_bank.list_labels()})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/enroll_sign/<label>", methods=["DELETE"])
def delete_enrolled_sign(label):
    pipe = get_pipeline()
    if not pipe.delete_custom_sign(label):
        return jsonify({"status": "error", "message": f"Custom sign '{label}' not found."}), 404
    return jsonify({"status": "success", "deleted": label, "custom_signs": pipe.isolated.prototype_bank.list_labels()})


def _run_with_uploaded_video(fn):
    if "video" not in request.files:
        return jsonify({"status": "error", "message": "Missing multipart 'video' file."}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"status": "error", "message": "Empty filename."}), 400
    suffix = Path(f.filename).suffix or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            f.save(tmp_path)
        result = fn(tmp_path, Path(f.filename).name)
        return jsonify({"status": "success", "result": result})
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route("/upload_video", methods=["POST"])
def upload_video():
    pipe = get_pipeline()
    mode = request.form.get("mode") or pipe.mode

    def _run(tmp_path: str, orig_name: str):
        res = pipe.process_video_file(tmp_path, mode=mode)
        res["video"] = orig_name
        return res

    return _run_with_uploaded_video(_run)


@app.route("/compare_video", methods=["POST"])
def compare_video():
    pipe = get_pipeline()

    def _run(tmp_path: str, orig_name: str):
        res = pipe.compare_video_models(tmp_path)
        res["video"] = orig_name
        return res

    return _run_with_uploaded_video(_run)


@app.route("/compare_ref/<path:sign>")
def compare_ref(sign):
    pipe = get_pipeline()
    try:
        idx = int(request.args.get("idx", 0))
    except ValueError:
        idx = 0
    try:
        vid_path = pipe.catalog.get_or_fetch_ref_video(sign, idx=idx, allow_download=True)
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 502
    if vid_path is None or not vid_path.exists():
        return jsonify({"status": "error", "message": f"No reference video found for '{sign}'."}), 404
    res = pipe.compare_video_models(str(vid_path))
    res["target_sign"] = sign
    return jsonify({"status": "success", "result": res})


@app.route("/benchmark_results")
def benchmark_results():
    pipe = get_pipeline()
    return jsonify(pipe.get_review_metrics())


@app.route("/export_transcript")
def export_transcript():
    pipe = get_pipeline()
    fmt = request.args.get("format", "txt").lower()
    with pipe._lock:
        hist = list(pipe.current_state.get("transcript_history", []))
    if fmt == "json":
        return jsonify({"transcript": hist})
    lines = [f"[{h.get('timestamp', '')}] ({h.get('mode', '')}/{h.get('mood', '')}) {h.get('english', '')}" for h in hist]
    return Response("\n".join(lines), mimetype="text/plain", headers={"Content-Disposition": "attachment; filename=asl_transcript.txt"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5055))
    print(f"\n{'=' * 72}")
    print("🚀 SignMamba-ASL Full Product Studio Ready!")
    print(f"👉 Local Access URL: http://localhost:{port}")
    print(f"{'=' * 72}\n")
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)
