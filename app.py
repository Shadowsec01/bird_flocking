"""
╔══════════════════════════════════════════════════════════════╗
║  FILE 2 of 2 — app.py                                       ║
║  FlockAI : Flask Web Application & REST API                 ║
╠══════════════════════════════════════════════════════════════╣
║  PURPOSE                                                     ║
║    Serve the HTML frontend, expose REST API endpoints for   ║
║    the real-time simulation, and provide a backend config   ║
║    system so the lecturer can update student info without   ║
║    editing the HTML.                                         ║
╠══════════════════════════════════════════════════════════════╣
║  API ENDPOINTS                                               ║
║    GET  /         → serve index.html                        ║
║    GET  /health   → server health check                     ║
║    GET  /step     → advance simulation 1 frame              ║
║    POST /control  → change weights / num boids              ║
║    POST /action   → reset / scatter / add / remove          ║
║    POST /train    → train KNN model                         ║
║    GET  /snapshot → current sim config                      ║
║    GET  /student  → student info JSON                       ║
║    POST /student  → update student info (backend only)      ║
║    GET  /dataset  → first 25 rows of CSV                    ║
╠══════════════════════════════════════════════════════════════╣
║  STUDENT CONFIG                                              ║
║    Edit student_config.json directly OR post to /student.   ║
╠══════════════════════════════════════════════════════════════╣
║  DEPLOYMENT                                                  ║
║    Local  :  python app.py                                   ║
║    Render :  gunicorn app:app  (render.yaml provided)       ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import json
import logging
from datetime import datetime

from flask import Flask, jsonify, request
from flask_cors import CORS

from boid_model import FlockSimulation, DATASET_PATH

# ── Logging ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ── Flask init ─────────────────────────────────────────────
app = Flask(__name__, static_folder=".", template_folder=".")
CORS(app)

# ══════════════════════════════════════════════════════════
# STUDENT CONFIGURATION
# ══════════════════════════════════════════════════════════
# HOW TO SET STUDENT INFO FROM THE BACKEND (no HTML editing):
#
#   Option 1 — Edit student_config.json directly, then restart.
#
#   Option 2 — HTTP POST (server must be running):
#     curl -X POST http://localhost:5000/student \
#          -H "Content-Type: application/json" \
#          -d '{"full_name":"Emeka Obi","reg_number":"CSC/21/1234",
#               "department":"Computer Science"}'
#
STUDENT_CONFIG_PATH = "student_config.json"

DEFAULT_STUDENT = {
    "full_name":   "OKPOCHA BRIGHT CHIBUIKE",
    "reg_number":  "20231381462",
    "department":  "CYBERSECURITY",
    "institution": "Federal University of Technology, Owerri (FUTO)",
    "course":      "CSC 309 — Artificial Intelligence",
    "project":     "Flocking Behaviour Simulation using Reynolds Boid AI",
    "updated_at":  datetime.utcnow().isoformat() + "Z",
}


def load_student_config() -> dict:
    """
    Load student_config.json from disk.
    Creates the file with defaults if it does not exist.
    """
    if not os.path.exists(STUDENT_CONFIG_PATH):
        save_student_config(DEFAULT_STUDENT)
        return dict(DEFAULT_STUDENT)
    with open(STUDENT_CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def save_student_config(data: dict) -> None:
    """Persist updated student info to student_config.json."""
    data["updated_at"] = datetime.utcnow().isoformat() + "Z"
    with open(STUDENT_CONFIG_PATH, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


# Ensure config file exists at startup
load_student_config()

# ══════════════════════════════════════════════════════════
# SIMULATION SINGLETON
# One FlockSimulation shared across all requests (single-user demo).
# ══════════════════════════════════════════════════════════
sim = FlockSimulation(num_boids=40)

# Auto-train KNN if no model file exists yet
if not os.path.exists("knn_model.pkl"):
    log.info("No saved KNN model — training on startup …")
    result = sim.train_knn(DATASET_PATH)
    log.info("KNN ready: accuracy=%.1f%%", result.get("accuracy", 0))


# ══════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the main HTML frontend page."""
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    if not os.path.exists(html_path):
        return "<h2>index.html not found — place it alongside app.py.</h2>", 404
    with open(html_path, encoding="utf-8") as fh:
        return fh.read(), 200, {"Content-Type": "text/html; charset=utf-8"}


@app.route("/health")
def health():
    """
    Health check — frontend polls this on page load.
    Returns server status, KNN readiness, and boid count.
    """
    return jsonify({
        "status":    "ok",
        "knn_ready": sim.knn is not None,
        "num_boids": len(sim.boids),
        "frame":     sim.frame,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    })


@app.route("/step")
def step():
    """
    Advance the simulation one frame.

    The frontend calls this ~30× per second using
    requestAnimationFrame + fetch to drive the live animation.

    Returns:
      frame      : int   — current frame counter
      boids      : list  — each boid's position, velocity, colour, rule
      analytics  : dict  — order parameter, speed, radius, knn state
    """
    state = sim.step()
    return jsonify(state)


@app.route("/control", methods=["POST"])
def control():
    """
    Update Reynolds rule weights and/or boid count at runtime.

    JSON body (all optional):
      sep       : float  separation weight  [0.0 – 3.0]
      ali       : float  alignment weight   [0.0 – 3.0]
      coh       : float  cohesion weight    [0.0 – 3.0]
      num_boids : int    target boid count  [5 – 150]

    Sliders in the control panel send requests here.
    """
    body = request.get_json(silent=True) or {}

    sep = float(body.get("sep", sim.w_sep))
    ali = float(body.get("ali", sim.w_ali))
    coh = float(body.get("coh", sim.w_coh))
    sim.set_weights(sep, ali, coh)

    if "num_boids" in body:
        n    = max(5, min(150, int(body["num_boids"])))
        diff = n - len(sim.boids)
        if diff > 0:
            for _ in range(diff):
                sim.add_boid()
        elif diff < 0:
            for _ in range(-diff):
                sim.remove_boid()

    log.info("Control: sep=%.2f ali=%.2f coh=%.2f boids=%d",
             sim.w_sep, sim.w_ali, sim.w_coh, len(sim.boids))
    return jsonify(sim.get_state_snapshot())


@app.route("/action", methods=["POST"])
def action():
    """
    Trigger a named simulation action.

    JSON body:
      { "action": "reset" | "scatter" | "add" | "remove",
        "value":  <optional int for reset boid count> }

    reset   : reinitialise all boids (preserves weights + KNN)
    scatter : randomise positions + velocities (shows disorder → order)
    add     : spawn one extra boid
    remove  : delete one boid
    """
    body  = request.get_json(silent=True) or {}
    act   = body.get("action", "")
    value = body.get("value", None)

    if act == "reset":
        sim.reset(num_boids=int(value) if value else None)
    elif act == "scatter":
        sim.scatter()
    elif act == "add":
        sim.add_boid()
    elif act == "remove":
        sim.remove_boid()
    else:
        return jsonify({"error": f"Unknown action: '{act}'"}), 400

    log.info("Action executed: %s", act)
    return jsonify({"ok": True, "action": act, **sim.get_state_snapshot()})


@app.route("/train", methods=["POST"])
def train():
    """
    (Re-)train the KNN classifier on the flocking dataset.
    Called by the 'Train KNN' button in the UI.
    Returns accuracy and class information.
    """
    log.info("KNN training triggered via /train")
    result = sim.train_knn(DATASET_PATH)
    if "error" in result:
        return jsonify(result), 500
    return jsonify(result)


@app.route("/snapshot")
def snapshot():
    """Current simulation config — used to sync UI on page load."""
    return jsonify(sim.get_state_snapshot())


@app.route("/student", methods=["GET"])
def get_student():
    """
    Return student information as JSON.
    The frontend fetches this on load to populate the student card.
    """
    return jsonify(load_student_config())


@app.route("/student", methods=["POST"])
def update_student():
    """
    Update student information from the backend.

    USAGE (no UI needed — run this in a terminal):
      curl -X POST http://localhost:5000/student \\
           -H "Content-Type: application/json" \\
           -d '{
                 "full_name":   "Chukwuemeka Okonkwo",
                 "reg_number":  "CSC/2021/1234",
                 "department":  "Computer Science",
                 "institution": "FUTO",
                 "course":      "CSC 309 — Artificial Intelligence",
                 "project":     "Flocking Behaviour Simulation"
               }'

    Accepted fields: full_name, reg_number, department,
                     institution, course, project.
    Any field omitted keeps its current value.
    """
    body = request.get_json(silent=True)
    if not body:
        return jsonify({"error": "JSON body required"}), 400

    current  = load_student_config()
    fields   = ["full_name", "reg_number", "department",
                "institution", "course", "project"]
    for f in fields:
        if f in body and isinstance(body[f], str):
            current[f] = body[f].strip()

    save_student_config(current)
    log.info("Student config updated for: %s", current.get("full_name"))
    return jsonify(current)


@app.route("/dataset")
def dataset_preview():
    """
    Return first 25 rows of the training CSV as JSON.
    Shown in the Dataset tab to explain what data the model learned from.
    """
    import csv
    rows = []
    try:
        with open(DATASET_PATH, encoding="utf-8") as fh:
            for i, row in enumerate(csv.DictReader(fh)):
                if i >= 25:
                    break
                rows.append(row)
    except FileNotFoundError:
        return jsonify({"error": "flocking_dataset.csv not found"}), 404
    return jsonify({"rows": rows, "file": DATASET_PATH})


# ══════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("=== FlockAI starting on port %d ===", port)
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)