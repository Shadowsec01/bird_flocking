"""
╔══════════════════════════════════════════════════════════════╗
║  FILE 1 of 2 — boid_model.py                                ║
║  FlockAI : Boid Flocking Simulation Engine                  ║
╠══════════════════════════════════════════════════════════════╣
║  PURPOSE                                                     ║
║    Define and run the AI flocking model that simulates how   ║
║    birds (called "boids") move in coordinated groups —       ║
║    the same mathematics behind the murmurations of starlings,║
║    schooling fish, and CGI crowds in movies like Batman      ║
║    Returns (2003).                                           ║
╠══════════════════════════════════════════════════════════════╣
║  AI MODELS USED                                              ║
║                                                              ║
║  1. Craig Reynolds' Boid Rules (1987) — Emergent AI          ║
║     ─────────────────────────────────────────────────        ║
║     Type : Rule-based Emergent / Agent-based AI              ║
║     What : Three simple steering rules applied to every      ║
║            agent (boid) independently each frame:            ║
║            • SEPARATION  – avoid crowding neighbours         ║
║            • ALIGNMENT   – steer toward average heading      ║
║            • COHESION    – steer toward center of mass       ║
║     Why  : Complex realistic group behaviour emerges from    ║
║            local rules — no central controller needed.       ║
║            This is the foundation of every commercial        ║
║            flocking system (NVIDIA, Pixar, EA Sports).       ║
║                                                              ║
║  2. K-Nearest Neighbours (KNN) — Supervised Learning         ║
║     ─────────────────────────────────────────────────        ║
║     Type : Supervised Machine Learning (sklearn)             ║
║     What : Trained on the flocking_dataset.csv to learn      ║
║            what "rule" (flocking vs wandering) a boid        ║
║            would apply given its spatial context             ║
║            (num_neighbours, avg_neighbour_dist, speed).      ║
║     Why  : Demonstrates how a data-driven ML model can       ║
║            replicate or predict emergent behaviour rather    ║
║            than hand-coding every rule.                      ║
║                                                              ║
║  3. Statistical Analysis — Descriptive Analytics             ║
║     ─────────────────────────────────────────────────        ║
║     Type : Descriptive / Analytical AI                       ║
║     What : Per-frame metrics: order parameter (alignment     ║
║            coherence 0–1), average speed, flock cohesion     ║
║            radius, and neighbour density. Displayed live     ║
║            in the dashboard panel.                           ║
║     Why  : Quantifies emergent order — the hallmark metric   ║
║            in all published flocking research papers.        ║
╠══════════════════════════════════════════════════════════════╣
║  PYTHON 3.13+ COMPATIBLE                                     ║
║  Dependencies: numpy, pandas, scikit-learn (all stdlib-safe) ║
╚══════════════════════════════════════════════════════════════╝
"""

import math
import random
import pickle
import os
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier      # KNN model
from sklearn.preprocessing import StandardScaler        # feature scaling
from sklearn.model_selection import train_test_split    # dataset split
from sklearn.metrics import accuracy_score              # evaluation metric

# ── Logging ───────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════
# SIMULATION CONSTANTS
# ══════════════════════════════════════════════════════════
CANVAS_W     = 800         # simulation canvas width  (pixels)
CANVAS_H     = 600         # simulation canvas height (pixels)
MAX_SPEED    = 3.0         # maximum boid speed (units / frame)
MIN_SPEED    = 0.5         # minimum boid speed to prevent stalling
VISION_RANGE = 80          # how far a boid can "see" its neighbours
SEP_RANGE    = 28          # distance at which separation kicks in

# Reynolds rule weight coefficients
# Higher = stronger influence on steering
W_SEPARATION = 1.4         # avoid crowding (strongest — prevents collision)
W_ALIGNMENT  = 1.0         # match neighbour headings
W_COHESION   = 0.85        # move toward centre of local group

# KNN model paths
KNN_MODEL_PATH  = "knn_model.pkl"
SCALER_PATH     = "knn_scaler.pkl"
DATASET_PATH    = "flocking_dataset.csv"


# ══════════════════════════════════════════════════════════
# DATACLASS: Vec2 — 2D vector with operator overloading
# ══════════════════════════════════════════════════════════
@dataclass
class Vec2:
    """
    Lightweight 2-D vector used for boid positions and velocities.

    Provides: +, -, *, magnitude, normalise, limit.
    Using a dataclass (Python 3.7+) instead of a tuple keeps code
    readable and avoids index-based access bugs.
    """
    x: float = 0.0
    y: float = 0.0

    def __add__(self, o: "Vec2") -> "Vec2":
        return Vec2(self.x + o.x, self.y + o.y)

    def __sub__(self, o: "Vec2") -> "Vec2":
        return Vec2(self.x - o.x, self.y - o.y)

    def __mul__(self, s: float) -> "Vec2":
        return Vec2(self.x * s, self.y * s)

    def magnitude(self) -> float:
        """Euclidean length of this vector."""
        return math.hypot(self.x, self.y)

    def normalise(self) -> "Vec2":
        """Return a unit vector (magnitude == 1) in the same direction."""
        m = self.magnitude()
        if m == 0:
            return Vec2(0, 0)
        return Vec2(self.x / m, self.y / m)

    def limit(self, max_val: float) -> "Vec2":
        """Clamp this vector's magnitude to max_val."""
        m = self.magnitude()
        if m > max_val and m > 0:
            return Vec2(self.x / m * max_val, self.y / m * max_val)
        return Vec2(self.x, self.y)

    def enforce_min(self, min_val: float) -> "Vec2":
        """If speed falls below min_val, scale up to avoid stalling."""
        m = self.magnitude()
        if 0 < m < min_val:
            return Vec2(self.x / m * min_val, self.y / m * min_val)
        if m == 0:
            # Random kick if completely stopped
            angle = random.uniform(0, 2 * math.pi)
            return Vec2(math.cos(angle) * min_val, math.sin(angle) * min_val)
        return Vec2(self.x, self.y)

    def to_list(self) -> list:
        return [round(self.x, 3), round(self.y, 3)]

    def heading_deg(self) -> float:
        """Direction of travel in degrees (0 = East, 90 = South)."""
        return math.degrees(math.atan2(self.y, self.x)) % 360


# ══════════════════════════════════════════════════════════
# CLASS: Boid — single agent in the simulation
# ══════════════════════════════════════════════════════════
class Boid:
    """
    Represents one bird (boid) in the simulation.

    Each boid has:
      - position : Vec2   (x, y on canvas)
      - velocity : Vec2   (dx, dy per frame)
      - colour   : str    (hex, for visual variety in the UI)

    On every frame update(), the three Reynolds rules are applied
    to compute a new velocity, then position is updated with
    toroidal (wrap-around) boundary conditions.
    """

    # Pre-defined colour palette — groups of boids get distinct colours
    COLOURS = [
        "#1a56db", "#e3342f", "#38a169", "#d69e2e",
        "#805ad5", "#dd6b20", "#2b6cb0", "#c53030",
    ]

    _id_counter = 0   # class-level auto-increment

    def __init__(self, x: float | None = None, y: float | None = None,
                 group: int = 0):
        """
        Initialise a boid at random (or given) position with a random velocity.

        Parameters
        ----------
        x, y  : initial position (random if None)
        group : colour-group index for visual distinction
        """
        Boid._id_counter += 1
        self.boid_id = Boid._id_counter

        # Position: random within canvas bounds
        self.pos = Vec2(
            x if x is not None else random.uniform(10, CANVAS_W - 10),
            y if y is not None else random.uniform(10, CANVAS_H - 10)
        )

        # Velocity: random direction, random speed between min and max
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(MIN_SPEED + 0.5, MAX_SPEED)
        self.vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)

        self.group  = group % len(self.COLOURS)
        self.colour = self.COLOURS[self.group]

        # Record which rule was dominant this frame (for analytics)
        self.last_rule: str = "initialising"

    # ──────────────────────────────────────────────────────
    # RULE 1: SEPARATION
    # ──────────────────────────────────────────────────────
    def _separation(self, neighbours: list["Boid"]) -> Vec2:
        """
        AI Rule 1 — Separation (Collision Avoidance)

        Steer AWAY from any boid within SEP_RANGE.
        The force is inversely proportional to distance:
        closer neighbours produce a stronger repulsion.

        This prevents the "all collapse to a single point" problem
        that would occur if only cohesion were applied.

        Mathematics:
          steer = Σ  (my_position - neighbour_position) / distance²
          (sum over all neighbours within SEP_RANGE)
        """
        steer = Vec2()
        count = 0
        for other in neighbours:
            diff = self.pos - other.pos
            dist = diff.magnitude()
            if 0 < dist < SEP_RANGE:
                # Weight by inverse distance: closer = stronger push
                steer = steer + diff.normalise() * (1.0 / dist)
                count += 1
        if count > 0:
            steer = steer * (1.0 / count)   # average
        return steer

    # ──────────────────────────────────────────────────────
    # RULE 2: ALIGNMENT
    # ──────────────────────────────────────────────────────
    def _alignment(self, neighbours: list["Boid"]) -> Vec2:
        """
        AI Rule 2 — Alignment (Velocity Matching)

        Steer TOWARD the average heading/velocity of local neighbours.
        This is what makes a flock move "as one" — every bird nudges
        its direction toward the consensus direction of those around it.

        Mathematics:
          avg_vel  = mean(neighbour velocities)
          steer    = avg_vel.normalise() * MAX_SPEED - my_vel
        """
        if not neighbours:
            return Vec2()

        avg = Vec2(
            sum(o.vel.x for o in neighbours) / len(neighbours),
            sum(o.vel.y for o in neighbours) / len(neighbours)
        )
        # Desired velocity = normalised average direction at max speed
        desired = avg.normalise() * MAX_SPEED
        steer   = desired - self.vel   # correction vector
        return steer.limit(0.3)        # cap steering force magnitude

    # ──────────────────────────────────────────────────────
    # RULE 3: COHESION
    # ──────────────────────────────────────────────────────
    def _cohesion(self, neighbours: list["Boid"]) -> Vec2:
        """
        AI Rule 3 — Cohesion (Flock Centering)

        Steer TOWARD the average position (center of mass) of neighbours.
        This keeps the group together and produces the tight-cluster
        appearance seen in real murmurations.

        Mathematics:
          center  = mean(neighbour positions)
          steer   = (center - my_position).normalise() * MAX_SPEED - my_vel
        """
        if not neighbours:
            return Vec2()

        center = Vec2(
            sum(o.pos.x for o in neighbours) / len(neighbours),
            sum(o.pos.y for o in neighbours) / len(neighbours)
        )
        desired = (center - self.pos).normalise() * MAX_SPEED
        steer   = desired - self.vel
        return steer.limit(0.25)

    # ──────────────────────────────────────────────────────
    # UPDATE: apply all rules, advance one simulation frame
    # ──────────────────────────────────────────────────────
    def update(self, all_boids: list["Boid"],
               w_sep: float = W_SEPARATION,
               w_ali: float = W_ALIGNMENT,
               w_coh: float = W_COHESION) -> None:
        """
        Advance this boid by one simulation frame.

        Steps:
          1. Find neighbours within VISION_RANGE.
          2. Compute the three steering forces.
          3. Combine forces using weight coefficients.
          4. Update velocity and position.
          5. Wrap position at canvas boundary (toroidal world).

        Parameters
        ----------
        all_boids         : full list of boids (to find neighbours)
        w_sep, w_ali, w_coh : rule weights (can be tuned at runtime)
        """
        # Step 1: Gather neighbours within vision range
        neighbours = [
            o for o in all_boids
            if o is not self and self._dist(o) < VISION_RANGE
        ]

        # Step 2: Compute steering forces for each rule
        sep_force = self._separation(neighbours) * w_sep
        ali_force = self._alignment(neighbours)  * w_ali
        coh_force = self._cohesion(neighbours)   * w_coh

        # Step 3: Combine all forces into a single acceleration
        acceleration = sep_force + ali_force + coh_force

        # Determine dominant rule for analytics display
        forces = {
            "separation": sep_force.magnitude(),
            "alignment":  ali_force.magnitude(),
            "cohesion":   coh_force.magnitude(),
        }
        if not neighbours:
            self.last_rule = "wandering"
        else:
            self.last_rule = max(forces, key=forces.get)

        # Step 4: Apply acceleration to velocity; clamp speed
        self.vel = (self.vel + acceleration).limit(MAX_SPEED)
        self.vel = self.vel.enforce_min(MIN_SPEED)

        # Step 5: Advance position, wrap at canvas edges (toroidal)
        self.pos.x = (self.pos.x + self.vel.x) % CANVAS_W
        self.pos.y = (self.pos.y + self.vel.y) % CANVAS_H

    def _dist(self, other: "Boid") -> float:
        """Euclidean distance to another boid."""
        return math.hypot(self.pos.x - other.pos.x,
                          self.pos.y - other.pos.y)

    def to_dict(self) -> dict:
        """Serialise this boid's state to a JSON-friendly dict."""
        return {
            "id":        self.boid_id,
            "x":         round(self.pos.x, 2),
            "y":         round(self.pos.y, 2),
            "vx":        round(self.vel.x, 3),
            "vy":        round(self.vel.y, 3),
            "heading":   round(self.vel.heading_deg(), 1),
            "speed":     round(self.vel.magnitude(), 3),
            "colour":    self.colour,
            "group":     self.group,
            "last_rule": self.last_rule,
        }


# ══════════════════════════════════════════════════════════
# CLASS: FlockSimulation — orchestrates all boids
# ══════════════════════════════════════════════════════════
class FlockSimulation:
    """
    Manages the full flock simulation.

    Holds a list of Boid instances, advances them each frame,
    and computes aggregate analytics used by the dashboard.

    Also owns the KNN classifier that is trained on historical
    flocking data and used to predict behaviour labels.
    """

    def __init__(self, num_boids: int = 40,
                 w_sep: float = W_SEPARATION,
                 w_ali: float = W_ALIGNMENT,
                 w_coh: float = W_COHESION):
        """
        Initialise the simulation with a given number of boids
        and optional custom rule weights.
        """
        Boid._id_counter = 0
        self.num_boids = num_boids
        self.w_sep = w_sep
        self.w_ali = w_ali
        self.w_coh = w_coh
        self.frame  = 0

        # Distribute boids across 4 colour groups
        self.boids: list[Boid] = [
            Boid(group=i % 4) for i in range(num_boids)
        ]

        # KNN classifier (loaded after training)
        self.knn: KNeighborsClassifier | None = None
        self.scaler: StandardScaler | None     = None

        # Load pre-trained KNN if available
        self._try_load_knn()

        log.info("FlockSimulation initialised: %d boids", num_boids)

    def step(self) -> dict:
        """
        Advance the entire simulation by one frame.

        Returns a state dict containing:
          - boids      : list of all boid states (for canvas rendering)
          - analytics  : aggregate flock metrics (for dashboard)
          - frame      : current frame number
        """
        # Update every boid using the current rule weights
        for boid in self.boids:
            boid.update(self.boids, self.w_sep, self.w_ali, self.w_coh)

        self.frame += 1
        analytics = self.compute_analytics()

        return {
            "frame":     self.frame,
            "boids":     [b.to_dict() for b in self.boids],
            "analytics": analytics,
        }

    # ──────────────────────────────────────────────────────
    # ANALYTICS: statistical metrics about the flock
    # ──────────────────────────────────────────────────────
    def compute_analytics(self) -> dict:
        """
        Compute real-time flock analytics for the dashboard.

        Metrics:
          order_parameter   – degree of velocity alignment (0=chaos, 1=perfect)
          avg_speed         – mean boid speed across the flock
          flock_radius      – standard deviation of positions (spread measure)
          neighbour_density – average number of visible neighbours per boid
          rule_breakdown    – count of boids currently using each rule
          knn_prediction    – KNN model's prediction for the flock state

        The ORDER PARAMETER is the key metric in flocking physics:
          Φ = | (1/N) Σ v̂ᵢ | where v̂ᵢ is the unit velocity of boid i
          Φ = 1 → perfect alignment (military march)
          Φ = 0 → random motion (no flocking)
        """
        if not self.boids:
            return {}

        speeds  = [b.vel.magnitude() for b in self.boids]
        avg_spd = float(np.mean(speeds))

        # Order parameter: magnitude of mean unit velocity vector
        unit_vels = [b.vel.normalise() for b in self.boids]
        mean_ux   = float(np.mean([v.x for v in unit_vels]))
        mean_uy   = float(np.mean([v.y for v in unit_vels]))
        order_param = math.hypot(mean_ux, mean_uy)   # 0–1

        # Flock radius: std of positions (how spread out the flock is)
        xs = [b.pos.x for b in self.boids]
        ys = [b.pos.y for b in self.boids]
        flock_radius = float(np.std(xs) + np.std(ys)) / 2.0

        # Neighbour density: average neighbours per boid
        density_total = 0
        for b in self.boids:
            density_total += sum(
                1 for o in self.boids
                if o is not b and b._dist(o) < VISION_RANGE
            )
        avg_density = density_total / max(len(self.boids), 1)

        # Rule breakdown: count dominant rules across all boids
        rule_counts: dict[str, int] = {}
        for b in self.boids:
            rule_counts[b.last_rule] = rule_counts.get(b.last_rule, 0) + 1

        # KNN prediction of flock state
        knn_label = self._knn_predict(avg_density, avg_spd, flock_radius)

        return {
            "order_parameter":   round(order_param, 4),
            "avg_speed":         round(avg_spd, 3),
            "flock_radius":      round(flock_radius, 2),
            "neighbour_density": round(avg_density, 2),
            "rule_breakdown":    rule_counts,
            "knn_state":         knn_label,
            "num_boids":         len(self.boids),
            "frame":             self.frame,
        }

    # ──────────────────────────────────────────────────────
    # KNN: predict flock state from aggregate features
    # ──────────────────────────────────────────────────────
    def _knn_predict(self, density: float, speed: float,
                     radius: float) -> str:
        """
        Use the trained KNN classifier to predict the overall
        flock behavioural state given three aggregate features.

        Features fed to KNN:
          density  → how many neighbours each boid sees on average
          speed    → average speed of the flock
          radius   → how spread out the flock is

        Returns one of: "highly_ordered", "flocking", "transitional",
                        "dispersed", or "wandering"
        """
        if self.knn is None or self.scaler is None:
            return "model_not_loaded"

        features = np.array([[density, speed, radius]])
        scaled   = self.scaler.transform(features)
        pred     = self.knn.predict(scaled)[0]
        return str(pred)

    # ──────────────────────────────────────────────────────
    # RUNTIME CONTROLS: add/remove boids, change weights
    # ──────────────────────────────────────────────────────
    def add_boid(self, x: float | None = None,
                 y: float | None = None) -> None:
        """Spawn a new boid (optionally at given position)."""
        group = len(self.boids) % 4
        self.boids.append(Boid(x=x, y=y, group=group))

    def remove_boid(self) -> None:
        """Remove the most recently added boid (if any)."""
        if self.boids:
            self.boids.pop()

    def set_weights(self, sep: float, ali: float, coh: float) -> None:
        """
        Update Reynolds rule weights at runtime.
        Called by the API when the user moves the sliders in the UI.

        sep, ali, coh must be in range [0.0, 3.0].
        """
        self.w_sep = max(0.0, min(3.0, sep))
        self.w_ali = max(0.0, min(3.0, ali))
        self.w_coh = max(0.0, min(3.0, coh))

    def reset(self, num_boids: int | None = None) -> None:
        """
        Reset the simulation with fresh random boids.
        Preserves rule weights and the trained KNN model.
        """
        Boid._id_counter = 0
        n = num_boids if num_boids is not None else self.num_boids
        self.num_boids = n
        self.boids = [Boid(group=i % 4) for i in range(n)]
        self.frame  = 0
        log.info("Simulation reset: %d boids", n)

    def scatter(self) -> None:
        """
        Scatter all boids to random positions with random velocities.
        Demonstrates contrast with ordered flocking — useful for
        showing how order emerges from chaos in the demo.
        """
        for b in self.boids:
            b.pos = Vec2(
                random.uniform(10, CANVAS_W - 10),
                random.uniform(10, CANVAS_H - 10)
            )
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(MIN_SPEED, MAX_SPEED)
            b.vel = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)
        self.frame = 0

    # ──────────────────────────────────────────────────────
    # KNN: train and save the classifier
    # ──────────────────────────────────────────────────────
    def train_knn(self, csv_path: str = DATASET_PATH) -> dict:
        """
        AI Model 2: Train a K-Nearest Neighbours classifier.

        KNN Algorithm:
          Given a new data point (density, speed, radius),
          find the K=5 closest training examples in feature space,
          and predict the majority class among those K neighbours.

        Training process:
          1. Load flocking_dataset.csv
          2. Engineer 3 aggregate features per simulation step
          3. Assign class labels from the "rule_applied" column
          4. Scale features with StandardScaler (zero mean, unit variance)
          5. Split 80% train / 20% test
          6. Fit KNeighborsClassifier(k=5, metric='euclidean')
          7. Report accuracy and save model to disk

        Why KNN for this task?
          - Intuitive: "is this flock state similar to past states?"
          - No assumptions about data distribution (unlike Naive Bayes)
          - Works well on small, well-structured datasets
          - Fast enough for real-time prediction per frame

        Returns accuracy report dict.
        """
        if not os.path.exists(csv_path):
            log.error("Dataset not found: %s", csv_path)
            return {"error": "Dataset file not found"}

        # ── Load dataset ──────────────────────────────────
        df = pd.read_csv(csv_path)
        log.info("KNN training: loaded %d rows from %s", len(df), csv_path)

        # ── Feature engineering ───────────────────────────
        # Aggregate per-step: compute mean features across all boids
        # Features used: num_neighbours, avg_neighbour_dist, |velocity|
        df["speed"] = np.sqrt(df["vx"]**2 + df["vy"]**2)

        step_features = df.groupby("step").agg(
            density  = ("num_neighbours",    "mean"),
            speed    = ("speed",             "mean"),
            radius   = ("avg_neighbour_dist","std"),
        ).fillna(0).reset_index()

        # Label: majority rule in each step
        step_labels = (
            df.groupby("step")["rule_applied"]
            .agg(lambda x: x.value_counts().idxmax())
            .reset_index()
        )
        step_features = step_features.merge(step_labels, on="step")

        # Map raw labels to enriched classes for richer prediction
        # (Demonstrates class engineering, a key ML skill)
        def label_state(row) -> str:
            d, s, r = row["density"], row["speed"], row["radius"]
            if d >= 8 and s > 2.0:
                return "highly_ordered"
            elif d >= 4:
                return "flocking"
            elif d >= 2:
                return "transitional"
            elif d > 0:
                return "dispersed"
            else:
                return "wandering"

        step_features["state"] = step_features.apply(label_state, axis=1)

        # ── Prepare X, y ─────────────────────────────────
        X = step_features[["density", "speed", "radius"]].values
        y = step_features["state"].values

        # ── Scale features ────────────────────────────────
        # StandardScaler: X_scaled = (X - mean) / std
        # Ensures KNN distance metric isn't dominated by large-range features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # ── Train/test split ──────────────────────────────
        # 80% training data, 20% held out for accuracy evaluation
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # ── Fit KNN (k=5) ─────────────────────────────────
        # k=5: predict from 5 nearest training neighbours
        # euclidean metric: standard L2 distance in feature space
        self.knn = KNeighborsClassifier(
            n_neighbors = 5,
            metric      = "euclidean",
            weights     = "distance",   # closer neighbours vote more strongly
        )
        self.knn.fit(X_train, y_train)

        # ── Evaluate ──────────────────────────────────────
        y_pred   = self.knn.predict(X_test)
        accuracy = float(accuracy_score(y_test, y_pred))
        log.info("KNN trained — test accuracy: %.2f%%", accuracy * 100)

        # ── Persist model and scaler to disk ──────────────
        with open(KNN_MODEL_PATH,  "wb") as f: pickle.dump(self.knn,    f)
        with open(SCALER_PATH,     "wb") as f: pickle.dump(self.scaler, f)
        log.info("KNN model saved to %s", KNN_MODEL_PATH)

        classes  = list(set(y))
        return {
            "accuracy":    round(accuracy * 100, 2),
            "num_samples": len(X),
            "classes":     classes,
            "features":    ["density", "speed", "radius"],
            "k":           5,
        }

    def _try_load_knn(self) -> None:
        """Load a previously trained KNN model from disk (if it exists)."""
        try:
            if os.path.exists(KNN_MODEL_PATH) and os.path.exists(SCALER_PATH):
                with open(KNN_MODEL_PATH,  "rb") as f: self.knn    = pickle.load(f)
                with open(SCALER_PATH,     "rb") as f: self.scaler = pickle.load(f)
                log.info("KNN model loaded from disk")
        except Exception as e:
            log.warning("Could not load KNN model: %s", e)
            self.knn = None
            self.scaler = None

    def get_state_snapshot(self) -> dict:
        """Return a concise snapshot of the current simulation state."""
        return {
            "frame":     self.frame,
            "num_boids": len(self.boids),
            "w_sep":     self.w_sep,
            "w_ali":     self.w_ali,
            "w_coh":     self.w_coh,
            "knn_ready": self.knn is not None,
        }


# ══════════════════════════════════════════════════════════
# STANDALONE TEST — run python boid_model.py
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    """
    Quick smoke-test:
      1. Train KNN on the dataset
      2. Run 5 simulation frames
      3. Print analytics to confirm everything works
    """
    log.info("=== FlockAI boid_model.py standalone test ===")

    sim = FlockSimulation(num_boids=30)

    # Train KNN
    result = sim.train_knn(DATASET_PATH)
    log.info("KNN training result: %s", result)

    # Run 5 steps and print analytics
    for i in range(5):
        state = sim.step()
        a = state["analytics"]
        log.info(
            "Frame %2d | order=%.3f | speed=%.2f | radius=%.1f "
            "| density=%.1f | knn=%s",
            state["frame"], a["order_parameter"], a["avg_speed"],
            a["flock_radius"], a["neighbour_density"], a["knn_state"]
        )

    log.info("=== Test complete ===")