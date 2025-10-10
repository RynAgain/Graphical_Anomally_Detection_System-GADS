Here’s a cleaned-up, concrete project overview you can drop into a README or proposal. I kept it practical and scoped for a Python PoC, with clear MVP, metrics, and a path to scale.

# Graphical Anomaly Detection System (GADS)

## 1) Objective

Build a **two-part** proof-of-concept that:

1. **Generates** controlled graphics runs with injected anomalies and ground truth.
2. **Detects & classifies** anomalies from frames in near-real time with minimal overhead.

Primary constraint: detector must stay lightweight enough not to introduce the very anomalies we’re trying to catch.

---

## 2) Scope

### In-scope anomaly classes (initial PoC)

**Visual Display**

* UI scaling defects
* Visual artifacts / compression blocks
* Missing textures / pink checkerboards
* Z-fighting
* Screen tearing
* Incorrect color spaces / gamma

**Performance**

* Unstable frame rate (spikes, stutter)
* Frame drops / freezes (short stalls)

**System**

* Black/white screen
* Resolution mismatch (render vs window)
* Full app crash (as terminal event signal)

**Rendering**

* Shadow/light leaks
* Shader compile/runtime fallbacks

> Each class gets a code (e.g., `VIS_UI_SCALE`, `PERF_JANK`, `SYS_BLACK`) and severity (`low|med|high`).

### Out-of-scope (PoC)

* Root-cause attribution to drivers/OS
* Per-engine deep internal telemetry
* Multi-monitor and HDR edge cases (future)

---

## 3) Success Criteria

**MVP acceptance**

* ≥ **90% precision** on injected anomalies across classes present in training.
* **≤ 8 ms** median detector overhead per frame at **1080p** input on mid-range GPU/CPU.
* **Recall ≥ 80%** on transient events (≤ 500 ms).

**Stretch**

* Temporal localization within **±200 ms**.
* Robustness to different window sizes and letterboxing.

---

## 4) System Architecture

```
+----------------------+        +----------------------+
|  Test Generation     |        |  Detection Service   |
|  (synthetic runner)  |  --->  |  (frame in -> label) |
|  - inject anomalies  | frames |  - per-frame &       |
|  - emit ground truth |  + GT  |    temporal models   |
+----------------------+        +----------+-----------+
                                          |
                                      detections
                                          v
                                 +--------+---------+
                                 |   Storage & UX   |
                                 |  - JSONL events  |
                                 |  - screenshots   |
                                 |  - simple UI     |
                                 +------------------+
```

**Data flow**

* **Generator** outputs frames + `ground_truth.jsonl`.
* **Detector** consumes frames (shared memory/pipe), emits `detections.jsonl` and on-event screenshots.
* **Evaluator** compares detections vs ground truth → metrics.

---

## 5) Test Generation Framework

**Capabilities**

* Render deterministic scenes at configurable resolutions (e.g., 640×360, 1280×720, 1920×1080).
* Programmatically **inject anomalies** with parameters:

  * Tearing: splice halves of consecutive frames.
  * Jank: drop/duplicate frames at specified cadence.
  * UI scale: warp HUD region with non-integer scaling.
  * Missing texture: patch areas with solid “debug” color.
  * Z-fighting: draw coplanar quads with perturbed depth.
  * Black screen: force full black for N frames.
* Emit **ground truth** events:

  ```json
  {"t": 12.384, "type":"PERF_JANK", "severity":"med", "params":{"drop_ratio":0.3}}
  ```

**Implementation sketch (Python)**

* Offscreen generation: `pyopengl`/`moderngl` or simple `pygame` + numpy post-effects.
* Frame pacing: fixed timestep loop (e.g., 60 Hz) with wall-clock control.
* Output: raw numpy frames or PNG sequence + `ground_truth.jsonl`.

---

## 6) Detection Model (lightweight first)

**Inputs**

* Current frame (RGB), target res passed as metadata.
* Optional **frame stack** of last `k` (e.g., 4) for temporal patterns.

**Baselines (fast & explainable)**

* **Heuristic + statistics**

  * **Tearing**: vertical edge discontinuity score via row-wise gradient jumps.
  * **Jank/freeze**: SSIM between consecutive frames + inter-arrival timing.
  * **UI scale/missing textures**: region templates + color histogram outliers.
  * **Black screen**: luminance variance threshold.
* **Shallow ML**

  * Frame-diff features → small classifier (LogReg/LightGBM) for `PERF_JANK`.
  * Texture features (LBP/Haralick) for `VIS_ARTIFACT`.

**Neural (optional PoC)**

* Tiny CNN (e.g., MobileNetV3-tiny) on downscaled frames (e.g., 224²).
* Temporal head: 1D conv over last 8 SSIM/variance stats (micro-cost).

**Performance targets**

* Preprocess + heuristics < **4 ms**
* Tiny CNN inference < **4 ms** (batched 1)
* Zero GPU dependency requirement (runs CPU if needed)

---

## 7) Evaluation Plan

**Datasets**

* **Synthetic**: generated with known anomaly windows (train/val/test split by seed).
* **Natural** (later): short captures from real apps/games with labeled issues.

**Metrics**

* **Per-class** precision/recall/F1.
* **Event IoU** over time windows (to score onset/offset).
* **Latency** (detection time - event start).
* **Overhead** (ms/frame) at 720p & 1080p.

**Procedure**

* Sweep thresholds on dev set → lock config → test once.
* Report confusion matrix and PR curves.

---

## 8) Deliverables

* `gads/`

  * `gen/` – synthetic scene & anomaly injectors
  * `detect/` – detector package (heuristics + optional tiny CNN)
  * `eval/` – scorer & report generator
  * `ui/` – minimal web viewer for timelines + screenshots
  * `configs/` – YAML for runs
* **Artifacts**

  * `ground_truth.jsonl`, `detections.jsonl`, `metrics.json`
  * Event screenshots (PNG) per detection

**Example config (YAML)**

```yaml
run:
  seed: 42
  fps: 60
  resolution: [1280, 720]
inject:
  - type: PERF_JANK
    start_s: 10.0
    duration_s: 2.0
    drop_ratio: 0.3
  - type: VIS_UI_SCALE
    start_s: 20.0
    duration_s: 1.0
    scale_factor: 1.125
detect:
  frame_stack: 4
  enable_cnn: false
  thresholds:
    freeze_ssim: 0.995
    black_var: 2.0
output_dir: ./runs/exp_001
```

**Detection event schema**

```json
{
  "t": 12.401,
  "type": "PERF_JANK",
  "severity": "med",
  "score": 0.87,
  "frame_idx": 744,
  "screenshot": "runs/exp_001/dets/000744.png",
  "meta": {"fps": 60, "res": [1280,720]}
}
```

---

## 9) API (path to scale)

**Local PoC API (FastAPI)**

* `POST /detect/frame` → returns anomalies for a frame (base64 or shared mem handle)
* `POST /detect/sequence` → batch with timestamps
* `GET /health`, `GET /metrics` (Prometheus)
* **Contracts**: stable anomaly codes, confidence scores, and latency budget in headers

**At scale**

* Pluggable **capture adapters** (DXGI/OpenCV/OBS/engine hooks)
* **Per-engine profiles** (Unity, Unreal) for HUD regions & known artifacts
* Multi-tenant service with GPU scheduling; backpressure & sampling for heavy loads

---

## 10) Risks & Mitigations

* **Domain gap (synthetic → real):** add light noise, postprocess, color jitter; collect small real dataset.
* **Overhead creep:** enforce budgets with CI benchmarks; fail builds exceeding ms/frame thresholds.
* **Label drift:** lock taxonomy & write migration script for codes/severity.
* **False positives on stylistic effects:** allow per-title whitelists (e.g., intentional film grain).

---

11) end goal
end goal is to be able to use this detector with a .csv fiel of game paths and resolutions to do some real tests.

---

## 12) Minimal Code Skeleton

```
gads/
  gen/
    __init__.py
    runner.py         # fixed timestep render loop
    injectors.py      # anomaly injectors
    ground_truth.py
  detect/
    __init__.py
    pipeline.py       # preprocess, feature calc
    heuristics.py     # SSIM, diff, tearing score
    tiny_cnn.py       # optional
    api.py            # FastAPI app
  eval/
    scorer.py         # event IoU, PR curves
    report.py         # metrics.json + HTML
  ui/
    app.py            # simple Flask/Static viewer
  configs/
    default.yaml
```
