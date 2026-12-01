# PRISM-AID
**Agentic AI-Powered Multimodal Disaster Assessment and Emergency Response Intelligence Platform**

A runnable hackathon prototype implementing an evidence-to-action workflow with a FastAPI backend, SQLite persistence, an interactive Leaflet map, upload handling, seven structured specialist-agent modules, transparent prioritisation, coordinate-error evaluation, and CSV/GeoJSON/Markdown exports.

## Important integrity notes
- **Demo mode:** built-in synthetic illustrative scenario. It is explicitly labelled and must not be represented as a real disaster observation.
- **Real upload mode:** stores and inspects uploaded files. Real object detections are produced only when a compatible YOLO model is configured. Without one, the app reports that inference was not run; it does not invent detections.
- No live satellite feed, live UAV connection, confirmed road routing, structural safety certification, or autonomous dispatch is included.
- Coordinates are not inferred from ordinary image pixels. The demo's map points are synthetic.
- The 10 m positional target is evaluated only against coordinate pairs independently entered by the user.

## Run on Windows
1. Install Python 3.10 or newer.
2. Open PowerShell in the extracted `PRISM-AID` folder.
3. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Install backend dependencies:
   ```powershell
   pip install -r backend/requirements.txt
   ```
5. Start the server:
   ```powershell
   uvicorn backend.main:app --reload
   ```
6. Open **http://127.0.0.1:8000**.
7. API documentation: **http://127.0.0.1:8000/docs**.

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## First demonstration
1. Open **Data Acquisition**.
2. Create an event (e.g. "Flood Response Demo").
3. Return to **Command Centre**.
4. Click **Run demo scenario**.
5. Explore the seven agent outputs, map, priorities and recommendations.
6. Try CSV, GeoJSON and report exports.
7. Try the accuracy evaluation with two coordinate pairs.

## Real image inference (optional)
This prototype supports optional Ultralytics YOLO inference for uploaded images:
1. Install a compatible model package in the same virtual environment: `pip install ultralytics`.
2. Set `YOLO_MODEL` to a locally available compatible model file path before starting the server.
3. Restart the server and upload an image.
4. Real mode will return model-produced classes, confidence values and bounding boxes. These are not automatically damage classifications or georeferenced locations.

Example PowerShell session:
```powershell
$env:YOLO_MODEL="C:\models\yolo11n.pt"
uvicorn backend.main:app --reload
```
Use a model appropriate to the imagery and object classes. A general object model may not reliably detect disaster-specific damage. Do not interpret generic classes as validated damage labels.

## Data support
- Images: PNG, JPG/JPEG, TIFF (metadata inspection; optional YOLO inference).
- Video: MP4, MOV, AVI (basic metadata inspection; frame-level video inference is not yet enabled).
- GIS: GeoJSON, JSON, CSV (upload persistence; detection export is GeoJSON/CSV).

## Architecture
- `frontend/index.html`: responsive dashboard, Leaflet map and browser-side API integration.
- `backend/main.py`: FastAPI endpoints, SQLite persistence, file handling, agent workflow, prioritisation, accuracy evaluation and exports.
- `data/uploads/`: uploaded datasets.
- `exports/`: generated files.

The seven agent modules are separate structured stages coordinated by `orchestrate()`. This is a transparent, deterministic prototype orchestration pipeline, not seven independently hosted LLMs. Gemini API integration and a production-grade asynchronous agent runtime are future integration points.

## Key API endpoints
- `GET /api/health`
- `GET/POST /api/events`
- `POST /api/events/{event_id}/upload`
- `POST /api/events/{event_id}/analyze?mode=demo|real`
- `GET /api/events/{event_id}/analysis`
- `GET /api/events/{event_id}/detections`
- `POST /api/events/{event_id}/accuracy`
- `GET /api/events/{event_id}/export/csv`
- `GET /api/events/{event_id}/export/geojson`
- `GET /api/events/{event_id}/report`
- `GET /api/map/{event_id}`

## Safety and operational limitations
This is a prototype for demonstration and decision support, not an operational emergency management system. Qualified authorities must verify observations, locations, route access, resource availability and all recommendations before action.
