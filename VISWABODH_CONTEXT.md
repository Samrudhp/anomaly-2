# TriFusion Project Context Pack (LLM-Ready)

## 1) What This Repository Is

TriFusion is a Python project for multimodal anomaly detection with two execution modes:

1. Live monitoring mode:
- Reads webcam frames and microphone audio in near-real time.
- Sends Tier 1 updates continuously over WebSocket.
- Triggers Tier 2 analysis only when Tier 1 flags a suspected anomaly.

2. Upload and batch mode:
- Accepts uploaded video files.
- Processes sampled frames.
- Emits progress and anomaly events over WebSocket.
- Saves anomaly frames and produces structured outputs.

It is a single FastAPI backend plus browser dashboards plus a CLI batch processor.

## 2) Top-Level Structure

- backend/
  - FastAPI app, dashboards, session and thread management, model pipelines, utilities.
- inference/
  - CLI batch processor for offline video folder processing and report generation.
- docs/
  - Project documentation (contains both implementation notes and aspirational claims; rely on code for truth).
- README.md, TriFusion.md
  - High-level project overview.

## 3) Runtime Components (Actual)

### Backend server
- FastAPI app with:
  - REST endpoints
  - WebSocket endpoints
  - static mounts for generated frames, videos, and results

### Session manager
- Single global session manager instance controls mode and resources.
- Tracks current mode: live, upload, or None.
- Uses thread lock for shared state.
- Starts and stops processing threads.
- Holds active websocket and anomaly event list.

### Tier pipelines
- Tier 1:
  - Pose + scene + audio (when available)
  - Threshold and rule-based fusion for Normal vs Suspected Anomaly
- Tier 2:
  - Advanced scene caption and anomaly + Groq LLM reasoning
  - Returns structured scores and reasoning text

### Utilities
- Audio capture and transcription (Whisper tiny/large + PyAudio + temp WAV files)
- Pose analysis (MediaPipe)
- Scene analysis (CLIP + BLIP)
- Fusion logic (Tier 1 thresholds, Tier 2 LLM prompt/JSON parsing/fallback)

### Dashboards
- live_dashboard.html connects to /ws/live
- upload_dashboard.html uploads file via REST and then connects to /ws/upload

### Batch CLI processor
- inference/batch_processor.py
- Scans inference/input/
- Processes videos using backend pipeline imports
- Writes per-video anomaly frames + JSON + HTML reports

## 4) API Surface (Implemented)

### HTTP routes
- GET /dashboard/live
- GET /dashboard/upload
- GET /dashboard
- GET /api/session/status
- POST /api/session/stop-live
- POST /api/session/force-stop
- POST /api/upload
- GET /api/anomalies
- GET /anomaly_events (legacy alias)
- GET /api/anomalies/{event_index}
- DELETE /api/anomalies
- GET /video_stream
- GET /
- GET /api/info

### WebSocket routes
- /ws/live
  - Client opens socket; server starts live mode worker.
  - Server emits tier1_update and anomaly messages.
- /ws/upload
  - Client sends JSON containing video_file_path.
  - Server emits started, progress, anomaly, complete, or error payloads.

## 5) WebSocket Message Shapes

### Live mode
- Tier 1 update:
  - type: tier1_update
  - frame_count, timestamp, status, details, tier1_result

- Anomaly event:
  - type: anomaly
  - frame_count, timestamp, frame_file
  - tier1_result
  - tier2_result
  - anomaly_index

### Upload mode
- Start:
  - type: started
  - total_frames, fps, session_dir

- Progress:
  - type: progress
  - frame_count, processed_count, total_frames
  - progress_percent, timestamp, status

- Anomaly:
  - same core shape as live anomaly event

- Complete:
  - type: complete
  - total_frames, processed_frames, anomalies_found
  - session_dir, anomaly_events

## 6) Concurrency Model (Actual)

- Threading is used, not multiprocessing.
- Key threads:
  - Live processor thread
  - Upload processor thread
  - Frame capture thread
  - Audio capture thread

- Synchronization:
  - threading.Lock for shared session state.
  - queue.Queue(maxsize=10) for frame producer-consumer.
  - Audio rolling buffer via deque(maxlen=32).

- Async integration:
  - FastAPI endpoints and websocket handlers are async.
  - Worker threads call asyncio.run(websocket.send_json(...)) to push messages.

## 7) Data and File Outputs

### Backend-generated folders
- anomaly_frames/
- recorded_videos/
- uploaded_videos/
- upload_results/session_YYYYMMDD_HHMMSS/anomaly_frames/

### Inference-generated folders
- inference/output/<video_name>/anomaly_frames/
- inference/reports/trifusion_analysis_<timestamp>.json
- inference/reports/trifusion_report_<timestamp>.html

## 8) Processing Logic Summary

1. Capture or read frame.
2. Sample frames (live and upload paths process every 10th frame or target about 3 FPS analysis rate).
3. Run Tier 1:
   - pose
   - audio transcript (if chunk or file available)
   - scene anomaly probability
   - threshold fusion -> status
4. If Tier 1 says Suspected Anomaly:
   - save frame image
   - run Tier 2 deep analysis
   - emit and store anomaly event
5. Continue until stop or end-of-video.
6. Return completion stats and saved outputs.

## 9) Dependencies and External Services

### Python packages used
- fastapi, uvicorn
- opencv-python
- mediapipe
- openai-whisper
- moviepy, pydub, pyaudio
- transformers, torch, torchvision
- groq
- numpy, pillow
- python-dotenv, websockets, python-multipart

### External key and config
- .env uses:
  - GROQ_API_KEY
  - MONGODB_URL and DATABASE_NAME are present in example, but MongoDB is not used in active pipeline code paths examined.

## 10) Implemented vs Not Implemented

### Implemented
- Single-process FastAPI backend
- Real-time + upload processing modes
- WebSocket streaming of status and anomalies
- Thread-based resource and session manager
- Tier 1 and Tier 2 inference flow
- Frame export and report generation in batch processor

### Not implemented (in code paths inspected)
- Docker and container setup files
- Kubernetes deployment manifests
- Message queue systems (RabbitMQ, Kafka, etc.)
- Distributed worker orchestration
- Load balancer logic
- Multiprocessing pools
- Persistent database usage in active runtime pipeline
- Explicit GPU device selection and orchestration logic

## 11) Known Code-Level Caveats

- Docs include strong marketing claims; code is more reliable for behavior.
- Some session manager resource key usage appears inconsistent (video_cap vs video_capture naming in different places).
- Forced thread termination path uses unsafe private thread stop behavior.
- Pose utility contains placeholder and redefined function patterns.
- Logging is aggressively suppressed through env vars and logger levels.

## 12) How To Run

### Backend web app
1. Install backend requirements.
2. Set GROQ_API_KEY in backend .env.
3. Run FastAPI server from backend:
   - uvicorn app:app --host 0.0.0.0 --port 8000
4. Open:
   - /dashboard/live or /dashboard/upload

### Batch inference
1. Put videos into inference/input/
2. Run:
   - python inference/batch_processor.py
3. Check:
   - inference/output/
   - inference/reports/

## 13) Reusable Prompt Block For Another LLM

Copy and use:

You are assisting on the TriFusion repository.

Project type:
- Python monolithic backend with FastAPI + WebSocket
- Two-tier anomaly pipeline (Tier 1 fast screening, Tier 2 deep reasoning)
- Thread-based concurrency (no multiprocessing, no distributed workers)

Core runtime:
- backend/app.py exposes REST + WS endpoints
- backend/session_manager.py controls live/upload sessions, resources, threads
- backend/tier1/* + backend/tier2/* run inference logic
- backend/utils/* contains audio/pose/scene/fusion implementations
- dashboards are plain HTML/JS in backend/live_dashboard.html and backend/upload_dashboard.html
- inference/batch_processor.py is CLI batch processor generating JSON/HTML reports

Endpoints:
- GET /dashboard/live, /dashboard/upload, /dashboard
- GET /api/session/status
- POST /api/session/stop-live
- POST /api/session/force-stop
- POST /api/upload
- GET /api/anomalies, GET /anomaly_events, GET /api/anomalies/{event_index}
- DELETE /api/anomalies
- WS /ws/live, WS /ws/upload
- GET /video_stream, GET /, GET /api/info

WS message types:
- live: tier1_update, anomaly
- upload: started, progress, anomaly, complete, error

Storage and output behavior:
- saves anomaly frames to backend/anomaly_frames or upload session folders
- batch mode writes inference/output/<video>/anomaly_frames and inference/reports/*.json and *.html

Important constraints:
- Do not assume Docker/K8s/distributed queue systems; not implemented.
- Do not assume GPU orchestration; not implemented in current code.
- Rely on code behavior over docs marketing claims.

When suggesting changes:
- Preserve existing API routes and WS message contracts unless explicitly asked to break compatibility.
- Keep session state thread-safe.
- Keep anomaly payload schema stable for dashboards.
