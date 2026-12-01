
from __future__ import annotations
import csv, json, os, shutil, sqlite3, uuid, math, mimetypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE / "data" / "uploads"
EXPORT_DIR = BASE / "exports"
DB_PATH = BASE / "backend" / "prism_aid.db"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".mp4", ".mov", ".avi", ".geojson", ".json", ".csv"}

app = FastAPI(title="PRISM-AID API", version="1.0.0",
              description="Evidence-to-action disaster intelligence prototype. Decision support only.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=str(BASE / "frontend")), name="static")

def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS events(
            id TEXT PRIMARY KEY, name TEXT NOT NULL, hazard TEXT, area TEXT, mode TEXT,
            created_at TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS uploads(
            id TEXT PRIMARY KEY, event_id TEXT, filename TEXT, stored_name TEXT,
            kind TEXT, size INTEGER, status TEXT, created_at TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS analyses(
            id TEXT PRIMARY KEY, event_id TEXT, mode TEXT, result_json TEXT, created_at TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS detections(
            id TEXT PRIMARY KEY, event_id TEXT, analysis_id TEXT, label TEXT,
            confidence REAL, damage TEXT, lat REAL, lon REAL, location_status TEXT,
            source TEXT, evidence TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS resources(
            id TEXT PRIMARY KEY, event_id TEXT, name TEXT, category TEXT, quantity INTEGER,
            status TEXT, lat REAL, lon REAL)""")

init_db()

class EventIn(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    hazard: str = "Flood"
    area: str = "Demo Area"
    mode: str = "demo"

class AccuracyIn(BaseModel):
    pairs: list[dict[str, float]]

def now():
    return datetime.now(timezone.utc).isoformat()

def get_event(event_id):
    with db() as c:
        row = c.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
    if not row: raise HTTPException(404, "Disaster event not found")
    return dict(row)

@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(BASE / "frontend" / "index.html")

@app.get("/api/health")
def health():
    return {"status":"ok","app":"PRISM-AID","version":"1.0.0",
            "capabilities":{"image_metadata":"Pillow","video_frames":"OpenCV optional",
            "yolo":"optional; requires YOLO_MODEL and ultralytics","gemini":"optional; not required",
            "georeferencing":"metadata/ground-truth dependent"}}

@app.get("/api/events")
def list_events():
    with db() as c:
        rows = c.execute("SELECT * FROM events ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]

@app.post("/api/events")
def create_event(payload: EventIn):
    event_id = str(uuid.uuid4())
    with db() as c:
        c.execute("INSERT INTO events VALUES(?,?,?,?,?,?)",
                  (event_id,payload.name,payload.hazard,payload.area,payload.mode,now()))
    return get_event(event_id)

@app.get("/api/events/{event_id}")
def event_detail(event_id: str):
    event = get_event(event_id)
    with db() as c:
        uploads = c.execute("SELECT id,filename,kind,size,status,created_at FROM uploads WHERE event_id=? ORDER BY created_at DESC",(event_id,)).fetchall()
        latest = c.execute("SELECT * FROM analyses WHERE event_id=? ORDER BY created_at DESC LIMIT 1",(event_id,)).fetchone()
    event["uploads"] = [dict(x) for x in uploads]
    event["latest_analysis"] = json.loads(latest["result_json"]) if latest else None
    return event

@app.post("/api/events/{event_id}/upload")
async def upload_file(event_id: str, file: UploadFile = File(...), kind: str = Form("auto")):
    get_event(event_id)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED: raise HTTPException(400, f"Unsupported file type: {suffix or 'unknown'}")
    upload_id = str(uuid.uuid4())
    stored = f"{upload_id}{suffix}"
    target = UPLOAD_DIR / stored
    size = 0
    try:
        with target.open("wb") as out:
            while chunk := await file.read(1024*1024):
                size += len(chunk)
                if size > 250*1024*1024: raise HTTPException(413, "File exceeds 250 MB limit")
                out.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    inferred = kind if kind != "auto" else (
        "video" if suffix in {".mp4",".mov",".avi"} else
        "gis" if suffix in {".geojson",".json",".csv"} else "imagery")
    with db() as c:
        c.execute("INSERT INTO uploads VALUES(?,?,?,?,?,?,?,?)",
                  (upload_id,event_id,file.filename,stored,inferred,size,"uploaded",now()))
    return {"id":upload_id,"filename":file.filename,"kind":inferred,"size":size,"status":"uploaded"}

def load_uploads(event_id):
    with db() as c:
        rows = c.execute("SELECT * FROM uploads WHERE event_id=? ORDER BY created_at",(event_id,)).fetchall()
    return [dict(r) for r in rows]

def image_facts(path: Path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return {"width":im.width,"height":im.height,"format":im.format,"mode":im.mode}
    except Exception as e:
        return {"error":str(e)}

def try_yolo(path: Path):
    model_path = os.getenv("YOLO_MODEL")
    if not model_path:
        return {"available":False,"reason":"YOLO_MODEL is not configured; no object inference was run.","detections":[]}
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        results = model(str(path), verbose=False)
        found=[]
        for result in results:
            names = result.names
            if result.boxes is None: continue
            for b in result.boxes:
                xyxy = [round(float(x),2) for x in b.xyxy[0].tolist()]
                found.append({"label":names[int(b.cls[0])],"confidence":round(float(b.conf[0]),4),
                              "bbox":xyxy,"source":path.name})
        return {"available":True,"reason":None,"detections":found}
    except Exception as e:
        return {"available":False,"reason":f"YOLO could not run: {e}","detections":[]}

def haversine(a,b,c,d):
    r=6371000
    p1,p2=math.radians(a),math.radians(c)
    dp=math.radians(c-a); dl=math.radians(d-b)
    x=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*r*math.asin(math.sqrt(x))

def run_demo(event):
    # Explicitly synthetic scenario: illustrative data, not a real observation.
    lat, lon = 13.0827, 80.2707
    detections = [
      {"label":"building","confidence":0.91,"damage":"Severe","lat":lat+0.004,"lon":lon+0.003,"location_status":"synthetic_demo_coordinate","source":"PRISM-AID demo scenario","evidence":"Synthetic scenario record; not derived from imagery."},
      {"label":"road_segment","confidence":0.86,"damage":"Possible","lat":lat+0.002,"lon":lon-0.004,"location_status":"synthetic_demo_coordinate","source":"PRISM-AID demo scenario","evidence":"Illustrative road disruption record; accessibility unverified."},
      {"label":"people_cluster","confidence":0.78,"damage":"Not applicable","lat":lat-0.003,"lon":lon+0.002,"location_status":"synthetic_demo_coordinate","source":"PRISM-AID demo scenario","evidence":"Synthetic affected-population indicator; not a people detection."},
      {"label":"critical_facility","confidence":0.99,"damage":"No visible damage","lat":lat-0.001,"lon":lon-0.003,"location_status":"synthetic_demo_coordinate","source":"PRISM-AID demo scenario","evidence":"Illustrative facility point; not verified."}
    ]
    return detections

def run_real(event_id):
    detections=[]
    processing=[]
    for item in load_uploads(event_id):
        path=UPLOAD_DIR/item["stored_name"]
        if item["kind"]=="imagery":
            facts=image_facts(path)
            yolo=try_yolo(path)
            processing.append({"file":item["filename"],"metadata":facts,"yolo":yolo})
            for d in yolo["detections"]:
                detections.append({"label":d["label"],"confidence":d["confidence"],"damage":"Unassessed",
                    "lat":None,"lon":None,"location_status":"unavailable_no_georeferencing_metadata",
                    "source":item["filename"],"evidence":f"YOLO inference; bbox={d['bbox']}"})
        elif item["kind"]=="video":
            try:
                import cv2
                cap=cv2.VideoCapture(str(path)); frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps=float(cap.get(cv2.CAP_PROP_FPS) or 0); cap.release()
                processing.append({"file":item["filename"],"video_frames":frames,"fps":fps,
                                   "note":"Video metadata inspected. Frame-level inference is not enabled unless configured separately."})
            except Exception as e:
                processing.append({"file":item["filename"],"error":str(e)})
        elif item["kind"]=="gis":
            processing.append({"file":item["filename"],"note":"GIS file stored. Upload valid GeoJSON for map layer parsing; CSV is retained for export/reference."})
    return detections, processing

AGENTS = [
 ("Satellite & UAV Vision Agent","Inspect uploaded imagery/video and identify supported visual objects."),
 ("Damage Assessment Agent","Classify visible damage only when evidence/model output supports it."),
 ("Georeferencing Agent","Attach coordinates only when supplied metadata or validated geospatial geometry exists."),
 ("Spatial Intelligence Agent","Relate detections to facilities and geographic context; flag unverified access."),
 ("Prioritisation & Risk Agent","Rank locations transparently using available evidence and explicit uncertainty."),
 ("Emergency Response Planning Agent","Suggest human-reviewed response options and resource categories."),
 ("Central Orchestrator Agent","Validate, reconcile, and consolidate structured agent outputs.")
]

def orchestrate(event, mode, detections, processing):
    agent_runs=[]
    # Each specialist produces a distinct structured result consumed by the next stage.
    agent_runs.append({"agent":AGENTS[0][0],"status":"completed","input":"event uploads","output":{"processed_files":len(processing),"detections":len(detections),"inference_note":"Actual YOLO results only if configured; demo observations are synthetic."}})
    damage_counts={}
    for d in detections: damage_counts[d["damage"]]=damage_counts.get(d["damage"],0)+1
    agent_runs.append({"agent":AGENTS[1][0],"status":"completed","input":"vision detections","output":{"damage_distribution":damage_counts,"caveat":"Visual categories are not structural safety certification."}})
    georef=sum(1 for d in detections if d.get("lat") is not None and d.get("lon") is not None)
    agent_runs.append({"agent":AGENTS[2][0],"status":"completed","input":"detections and metadata","output":{"georeferenced_records":georef,"unlocated_records":len(detections)-georef,"method":"Synthetic demo coordinates" if mode=="demo" else "No coordinates inferred without valid metadata."}})
    agent_runs.append({"agent":AGENTS[3][0],"status":"completed","input":"georeferenced records","output":{"mapped_records":georef,"route_access":"UNVERIFIED","note":"No route is represented as safe or confirmed accessible."}})
    priorities=[]
    for i,d in enumerate(detections):
        damage=d.get("damage","")
        score={"Severe":85,"Moderate":65,"Possible":48,"Critical":95}.get(damage,30)
        if d["label"]=="people_cluster": score=max(score,75)
        priority="Critical" if score>=85 else "High" if score>=65 else "Medium" if score>=45 else "Low"
        priorities.append({"detection_index":i,"label":d["label"],"score":score,"priority":priority,
                           "reason":f"Score based on visible category '{damage}' and object class '{d['label']}'.",
                           "confidence":d["confidence"],"uncertainty":"Population count, structural safety and route status are not verified."})
    agent_runs.append({"agent":AGENTS[4][0],"status":"completed","input":"damage and spatial outputs","output":{"priorities":priorities,"scoring":"Transparent prototype rule: damage severity baseline; people-cluster indicator floor 75. Not a validated operational risk model."}})
    recommendations=[]
    for p in priorities:
        resources=["assessment team"]
        if p["priority"] in ("Critical","High"): resources += ["rescue coordination","medical support","access assessment"]
        if p["label"]=="road_segment": resources += ["road engineering / route verification"]
        recommendations.append({"detection_index":p["detection_index"],"action":"Conduct human-led field verification and coordinate appropriate response.",
          "resource_categories":resources,"route_status":"Unverified; do not dispatch based solely on this output.",
          "reason":p["reason"]})
    agent_runs.append({"agent":AGENTS[5][0],"status":"completed","input":"prioritised locations","output":{"recommendations":recommendations,"dispatch":"No autonomous dispatch; human approval required."}})
    agent_runs.append({"agent":AGENTS[6][0],"status":"completed","input":"all specialist outputs","output":{"validation":"Structured outputs generated; synthetic and real modes remain separated.","limitations":["No live satellite feed","No verified ground-truth unless supplied","No confirmed road accessibility","No structural safety certification"]}})
    return agent_runs, priorities, recommendations

@app.post("/api/events/{event_id}/analyze")
def analyze(event_id: str, mode: str = "real"):
    event=get_event(event_id)
    if mode not in {"real","demo"}: raise HTTPException(400,"mode must be real or demo")
    if mode=="demo":
        detections=run_demo(event); processing=[{"file":"Built-in synthetic scenario","note":"All records are synthetic demonstration data."}]
    else:
        detections,processing=run_real(event_id)
        if not load_uploads(event_id): raise HTTPException(400,"Upload at least one supported file before real-data analysis.")
    agents,priorities,recommendations=orchestrate(event,mode,detections,processing)
    analysis_id=str(uuid.uuid4())
    result={"analysis_id":analysis_id,"event":event,"mode":mode,"label":"SYNTHETIC DEMONSTRATION" if mode=="demo" else "REAL UPLOAD WORKFLOW",
      "created_at":now(),"processing":processing,"detections":detections,"agents":agents,
      "priorities":priorities,"recommendations":recommendations,
      "integrity":{"synthetic":mode=="demo","live_satellite":False,"coordinates_verified":False,
        "human_review_required":True}}
    with db() as c:
        c.execute("INSERT INTO analyses VALUES(?,?,?,?,?)",(analysis_id,event_id,mode,json.dumps(result),now()))
        for d in detections:
            c.execute("INSERT INTO detections VALUES(?,?,?,?,?,?,?,?,?,?,?)",
              (str(uuid.uuid4()),event_id,analysis_id,d["label"],d["confidence"],d["damage"],d.get("lat"),d.get("lon"),
               d["location_status"],d["source"],d["evidence"]))
    return result

@app.get("/api/events/{event_id}/analysis")
def latest_analysis(event_id: str):
    get_event(event_id)
    with db() as c: row=c.execute("SELECT result_json FROM analyses WHERE event_id=? ORDER BY created_at DESC LIMIT 1",(event_id,)).fetchone()
    if not row: raise HTTPException(404,"No analysis yet")
    return json.loads(row["result_json"])

@app.get("/api/events/{event_id}/detections")
def detections(event_id: str):
    get_event(event_id)
    with db() as c: rows=c.execute("SELECT * FROM detections WHERE event_id=? ORDER BY rowid DESC",(event_id,)).fetchall()
    return [dict(r) for r in rows]

@app.post("/api/events/{event_id}/accuracy")
def accuracy(event_id: str, payload: AccuracyIn):
    get_event(event_id)
    if not payload.pairs: raise HTTPException(400,"Provide at least one estimated/ground-truth coordinate pair.")
    errors=[]
    for p in payload.pairs:
        required={"estimated_lat","estimated_lon","ground_truth_lat","ground_truth_lon"}
        if not required.issubset(p): raise HTTPException(400,"Each pair needs estimated_lat, estimated_lon, ground_truth_lat, ground_truth_lon.")
        errors.append(haversine(p["estimated_lat"],p["estimated_lon"],p["ground_truth_lat"],p["ground_truth_lon"]))
    mean=sum(errors)/len(errors)
    return {"count":len(errors),"individual_errors_m":[round(x,3) for x in errors],
            "mean_error_m":round(mean,3),"target_m":10,
            "status":"TARGET_MET_ON_SUPPLIED_PAIRS" if mean<=10 else "TARGET_NOT_MET",
            "warning":"This evaluates only the supplied coordinate pairs; it does not validate other detections."}

@app.get("/api/events/{event_id}/export/{kind}")
def export(event_id: str, kind: str):
    get_event(event_id)
    with db() as c:
        rows=c.execute("SELECT * FROM detections WHERE event_id=? ORDER BY rowid",(event_id,)).fetchall()
    data=[dict(r) for r in rows]
    if kind=="csv":
        path=EXPORT_DIR/f"{event_id}_detections.csv"
        if data:
            with path.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=list(data[0].keys())); w.writeheader(); w.writerows(data)
        else: path.write_text("id,event_id,label,confidence,damage,lat,lon,location_status,source,evidence\n")
        return FileResponse(path,filename=path.name,media_type="text/csv")
    if kind=="geojson":
        features=[]
        for d in data:
            if d["lat"] is None or d["lon"] is None: continue
            props={k:v for k,v in d.items() if k not in ("lat","lon","id")}
            features.append({"type":"Feature","geometry":{"type":"Point","coordinates":[d["lon"],d["lat"]]},"properties":props})
        path=EXPORT_DIR/f"{event_id}_detections.geojson"
        path.write_text(json.dumps({"type":"FeatureCollection","features":features},indent=2))
        return FileResponse(path,filename=path.name,media_type="application/geo+json")
    raise HTTPException(400,"kind must be csv or geojson")

@app.get("/api/events/{event_id}/report")
def report(event_id: str):
    get_event(event_id)
    with db() as c: row=c.execute("SELECT result_json FROM analyses WHERE event_id=? ORDER BY created_at DESC LIMIT 1",(event_id,)).fetchone()
    if not row: raise HTTPException(404,"Run an analysis first.")
    r=json.loads(row["result_json"])
    lines=[f"# PRISM-AID Disaster Assessment Report","",f"Event: {r['event']['name']}",f"Hazard: {r['event']['hazard']}",f"Area: {r['event']['area']}",
           f"Mode: {r['label']}",f"Generated: {r['created_at']}","","## Summary",
           f"- Detections: {len(r['detections'])}",f"- Priority locations: {len(r['priorities'])}",
           "- Live satellite access: not connected","- Human review: required","","## Detection and damage findings"]
    for i,d in enumerate(r["detections"]):
        lines.append(f"- {d['label']} | confidence {d['confidence']} | damage {d['damage']} | location {d.get('lat')}, {d.get('lon')} | {d['location_status']} | {d['evidence']}")
    lines += ["","## Priorities"]
    for p in r["priorities"]: lines.append(f"- {p['priority']} ({p['score']}/100): {p['label']} — {p['reason']}")
    lines += ["","## Response recommendations"]
    for x in r["recommendations"]: lines.append(f"- {x['action']} Resources: {', '.join(x['resource_categories'])}. Route: {x['route_status']}")
    lines += ["","## Limitations","- AI output is decision support, not confirmed fact.",
      "- No structural safety certification.","- Road accessibility is unverified.",
      "- Synthetic demonstration records must not be treated as real observations.",
      "- The 10 m positional target requires independent ground-truth validation."]
    path=EXPORT_DIR/f"{event_id}_report.md"; path.write_text("\n".join(lines),encoding="utf-8")
    return FileResponse(path,filename=path.name,media_type="text/markdown")

@app.get("/api/map/{event_id}")
def map_data(event_id: str):
    get_event(event_id)
    with db() as c: rows=c.execute("SELECT * FROM detections WHERE event_id=? AND lat IS NOT NULL AND lon IS NOT NULL",(event_id,)).fetchall()
    return {"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Point","coordinates":[r["lon"],r["lat"]]},
      "properties":{"label":r["label"],"damage":r["damage"],"confidence":r["confidence"],"location_status":r["location_status"],"source":r["source"]}} for r in rows]}

@app.get("/api/events/{event_id}/uploads")
def uploads(event_id: str):
    get_event(event_id)
    return [{k:v for k,v in x.items() if k!="stored_name"} for x in load_uploads(event_id)]
