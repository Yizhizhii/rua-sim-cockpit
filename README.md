# RUA AI-Friendly Robotic Cockpit & De-parameterized Experience Engine

A cross-platform (**macOS Apple Silicon/Intel & Windows**), zero-GPL (`Apache-2.0` / `MIT` / `BSD`) single-arm **Franka Emika Panda** MuJoCo dual-task simulation and **AI-friendly `1280×720` Robotic Cockpit** built for plug-and-play **Skydive** integration, **5-level Human Mentor Intervention (`M0–M4`)**, **De-parameterized Human Experience Distillation**, **HIL-SERL Dual Replay Buffers (`D_demo` + `D_RL`)**, and **dynamic L-C Closed-Loop Primitives**.

---

## 1. One-Command Quick Start (macOS & Windows)

### macOS (Apple Silicon `arm64` & Intel `x86_64`, Python 3.10–3.14)

```bash
git clone https://github.com/Yizhizhii/rua-sim-cockpit.git
cd rua-sim-cockpit

# Option 1: uv (fastest)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --only-binary=:all: -r requirements.txt

# Option 2: standard python3 venv
# python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Launch Task 1: Steady Water Carry (water_carry)
.venv/bin/python -B run_cockpit.py --task water_carry --port 8765

# Or Launch Task 2: Rectangular Lunchbox with Separable Lid (lunchbox_grasp)
.venv/bin/python -B run_cockpit.py --task lunchbox_grasp --variant standard --port 8765
```

> **macOS + Skydive Tip**: `mujoco==3.9.0` uses native **Core OpenGL (CGL)** for offscreen `mujoco.Renderer`, so `run_cockpit.py` runs directly with standard `python` (no `mjpython` and no `MUJOCO_GL=osmesa` needed). Open **`http://127.0.0.1:8765/ai`** in a `1280×720` browser window for **Skydive**, and open **`http://127.0.0.1:8765/mentor`** on a second monitor/window for live `M1`–`M4` human coaching!

### Windows (Python 3.13 + `uv`)

```powershell
cd C:\Users\Nion\.gemini\antigravity\scratch\rua_sim_cockpit
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe --only-binary=:all: -r requirements.txt

# Task 1: Steady Water Carry (water_carry)
.\.venv\Scripts\python.exe -B run_cockpit.py --task water_carry --port 8765

# Task 2: Rectangular Lunchbox with Separable Lid (lunchbox_grasp)
.\.venv\Scripts\python.exe -B run_cockpit.py --task lunchbox_grasp --variant standard --port 8765
```

> **Windows Note**: Do **not** set `MUJOCO_GL=osmesa` or `egl` on Windows. Native hidden-window WGL offscreen rendering (`~4 ms/frame`) runs out-of-the-box behind a dedicated single-thread OpenGL renderer inside `sim/base_arm_env.py`.

### Three Strictly Isolated Views

| URL | Audience | What It Shows |
| :--- | :--- | :--- |
| **`http://127.0.0.1:8765/ai`** | **AI / Skydive ONLY** | Pure **`1280×720`** fixed high-contrast AI Cockpit: `HEAD CAMERA` + `WRIST CAMERA` (pure RGB), pure-RGB `WATCHPOINT ROI` zoom, `REFERENCE ALERT` (`[Normal \| Precursor]` RGB crops + `<=100`-char qualitative principle), real-robot FK & gripper load bar, oversized clickable Action Pad + hotkeys + unlocked L-C Macros + Direct JSON input. **ZERO privileged simulation truth.** |
| **`http://127.0.0.1:8765/mentor`** | **Human Mentor** | Live cockpit preview + **5-Level Intervention Drawer (`M0` Observe, `M1` Language Hint, `M2` Cockpit Takeover, `M3` Continuous Keyboard Teleop, `M4` E-Stop/Rollback)**, click-on-camera Watchpoint ROI selector, live Experience DAG tree, HIL-SERL `D_demo`/`D_RL` counters, and intervention log. |
| **`http://127.0.0.1:8765/eval`** | **Researcher ONLY** | Post-hoc evaluation dashboard displaying hidden ground-truth simulator metrics (`slosh_peak_deg`, `water_particles_spilled`, `lid_separation_mm`, `object_to_target_xy_dist_m`). Strictly isolated from `/ai` and `/v1/ai/*`. |

---

## 2. Plug-and-Play Skydive Integration

### Mode A — Zero-Config Browser Direct (Recommended for GUI Skydive)
1. Start the server: `.\.venv\Scripts\python.exe -B run_cockpit.py --task water_carry --port 8765`
2. Point your Skydive browser / desktop agent directly at **`http://127.0.0.1:8765/ai`** (exact `1280×720` viewport, zero scrolling).
3. Open **`http://127.0.0.1:8765/mentor`** in your own window to watch, inject `M1` qualitative language guidance, or press **`M2 Takeover`** / **`M4 E-Stop`** at any instant (smoothly preempts AI's Motion Lease with HTTP `409` and zero position jump).
4. Supported AI hotkeys & clicks:
   - **Translate**: `W/S` (`±X`), `A/D` (`±Y`), `Q/E` (`±Z`)
   - **Wrist Rotate**: `Shift+W/S` (Pitch), `Shift+A/D` (Roll), `Shift+Q/E` (Yaw)
   - **Step Scale**: `1` (Coarse `60 mm`), `2` (Medium `25 mm`), `3` (Fine `8 mm`)
   - **Speed**: `Normal` / `Slow` / `Ultra-Slow`
   - **Gripper**: `O` (Open), `G` (Soft-Close), `F` (Firm-Close)
   - **Flow**: `Space` (Wait & Observe), `Enter` (Task Done), `Esc` (Cancel/Stop)
   - **Unlocked L-C Macros**: `F1` (`Level Slow Carry`), `F2` (`Calm Stabilize`), `F3` (`Narrow Low Grasp`), `F4` (`Gentle Release`)

### Mode B — Headless REST API / OpenAI VisionChat Client
Endpoints strictly guarded by `FirewallSanitizer`:
- `GET /v1/ai/panel.jpg` — Server-rendered `1280×720` pure AI cockpit JPEG
- `GET /v1/ai/prompt` — Full structured VisionChat prompt with retrieved `ExperienceCard`s, `/v1/vault/*.png` precursor comparison paths, unlocked L-C macros, and canonical Direct JSON action schema
- `GET /v1/ai/state` (alias `/v1/ai/observation`) & `WS /ws/ai` (alias `/v1/ai/stream`) — Real-robot proprioception & experience state
- `POST /v1/ai/action` — Execute Direct JSON action with Motion Lease validation (`409` if preempted by human M2/M3/M4)
- `POST /v1/human/{mode,hint,takeover,action,release,estop,clear_estop,watchpoint,roi,reset}` — 5-level human mentor endpoints

Plug in any OpenAI-compatible VisionChat / external Skydive model in 5 lines (zero GPL dependencies):

```python
from cockpit.skydive_bridge import OpenAIVisionSkydiveClient

client = OpenAIVisionSkydiveClient(
    cockpit_url="http://127.0.0.1:8765",
    api_base="https://api.openai.com/v1",   # or env SKYDIVE_API_BASE
    api_key="sk-...",                       # or env SKYDIVE_API_KEY
    model="gpt-4o",                         # or env SKYDIVE_MODEL
)
print(client.step_once())
```

---

## 3. Architecture & Core Guarantees

### Strict Zero-Privileged-Info Firewall
- **`sim/base_arm_env.py`**: `get_ai_observation()` enforces a 13-key runtime whitelist (`head_rgb`, `wrist_rgb`, proprioceptive FK `ee_pose`, `joint_positions_rad`, `gripper`, `phase`, `step_count`, `last_receipt`, etc.) and renders zero debug lines or invisible overlays.
- **`cockpit/skydive_bridge.py` (`FirewallSanitizer`)**: Recursively validates every `/v1/ai/*` payload and raises `FirewallViolationError` if any forbidden simulator truth key (`cup_pos_xyz`, `slosh_angle_deg`, `water_particles_spilled`, `lid_separation_mm`, `box_yaw_deg`, `object_to_target_xy_dist_m`, `success`, `reward`, etc.) appears.
- **`experience/roi_cropper.py`**: `WATCHPOINT ROI` zoom and `256×256` `[NORMAL | PRECURSOR]` extraction operate strictly on pure RGB pixel arrays and pixel-space normalized boxes (`[u0, v0, u1, v1]`), never 3D object coordinates.

### De-parameterized Experience Distillation Engine (`experience/`)
- **Three-Component Hybrid Store (`store.py`)**:
  - `graph.sqlite` — Condition-splitting DAG + hit/success/repeat-intervention tracking + automatic self-healing (auto-deprecates any card triggering 2 consecutive repeat human interventions).
  - `embeddings.npz` — 100% offline deterministic dual-key vectors (128-dim pure-RGB visual features + 256-dim multilingual Chinese/English n-gram text features).
  - `cards/*.json` & `vault/*.png` — Validated 5-slot `ExperienceCard` files + auto-extracted `256×256` `[NORMAL | PRECURSOR]` pure-RGB frame-diff comparison cards.
- **Hard De-parameterization Linter (`linter.py`)**: Programmatically rejects object-level magic numbers (`<=38%`, `3850`, `145mm`, `6.6 cm`, `15°`, `z < 0.04m`, `(0.45, -0.18, 0.24)`) and privileged simulator terms before any card can be saved.
- **Outcome-Gated Compilation (`compiler.py`)**: Only commits an `ExperienceCard` and unlocks its L-C closed-loop macro (`macro_registry.py`) after the physical outcome gate passes.
- **HIL-SERL Dual Replay Buffer (`hil_buffer.py`)**: Human intervention transitions (`M2`/`M3`) are strictly **dual-written** to both `D_demo` and `D_RL`; autonomous policy exploration transitions are written **only** to `D_RL`.

---

## 4. End-to-End Empirical Proof (`demo_progression.py`)

Run the complete 10-episode real-MuJoCo progression verification (strictly blind pure-RGB AI agent + real M1/M2/M4 human mentor intervention across both tasks and unseen variants):

```powershell
.\.venv\Scripts\python.exe -B demo_progression.py
```

### Verified Real-Physics Progression Results

| Task | Round | Variant | Human Interventions | Success | Key Physics Metric | Target XY Error | HIL Buffer (`D_demo` / `D_RL`) |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **`water_carry`** | **R1 Cold Start** | `standard` | `0` | **FAIL** | `11/28` spilled, peak slosh `34.0°` | `35.0 mm` | `0 / 15` |
| **`water_carry`** | **R2 Human M1+M2/M4** | `standard` | `1` | **PASS** | `0/28` spilled, peak slosh `11.8°` (card compiled + macro unlocked) | `10.7 mm` | `32 / 51` |
| **`water_carry`** | **R3 Exp Loaded** | `standard` | **`0`** | **PASS** | **`0/28` spilled**, peak slosh **`3.7°`** | **`9.6 mm`** | `32 / 88` |
| **`water_carry`** | **R4a Generalize** | `fuller_cup` | **`0`** | **PASS** | **`0/28` spilled**, peak slosh **`3.8°`** | **`8.7 mm`** | `32 / 125` |
| **`water_carry`** | **R4b Generalize** | `shifted_target` | **`0`** | **PASS** | **`0/28` spilled**, peak slosh **`4.0°`** | **`19.3 mm`** | `32 / 164` |
| **`lunchbox_grasp`** | **R1 Cold Start** | `standard` | `0` | **FAIL** | **`lid_only_lifted=True`**, lid sep `384.9 mm` | `360.0 mm` | `32 / 182` |
| **`lunchbox_grasp`** | **R2 Human M1+M2** | `standard` | `1` | **PASS** | `lid_sep=0.1 mm`, intact (card compiled + macro unlocked) | `17.7 mm` | `53 / 205` |
| **`lunchbox_grasp`** | **R3 Exp Loaded** | `standard` | **`0`** | **PASS** | **`lid_sep=0.2 mm`**, lid intact | **`7.7 mm`** | `53 / 228` |
| **`lunchbox_grasp`** | **R4a Generalize** | `rotated_45` (`-48°`) | **`0`** | **PASS** | **`lid_sep=0.2 mm`**, lid intact | **`37.4 mm`** | `53 / 252` |
| **`lunchbox_grasp`** | **R4b Generalize** | `shifted_pos` (`+38°`) | **`0`** | **PASS** | **`lid_sep=0.1 mm`**, lid intact | **`8.4 mm`** | `53 / 275` |

### Generated Verification Artifacts (`artifacts/`)
- Quantitative Progression Curves: `artifacts/progression_curves.png` & `artifacts/progression_report.json`
- AI `1280×720` Cockpit Screenshots (`water_carry`): `artifacts/cockpit_water_r1_fail.png`, `artifacts/cockpit_water_r2_takeover.png`, `artifacts/cockpit_water_r3_success.png`, `artifacts/cockpit_water_r4_fuller.png`, `artifacts/cockpit_water_r4_shifted.png`
- AI `1280×720` Cockpit Screenshots (`lunchbox_grasp`): `artifacts/cockpit_lunchbox_r1_fail.png`, `artifacts/cockpit_lunchbox_r2_takeover.png`, `artifacts/cockpit_lunchbox_r3_success.png`, `artifacts/cockpit_lunchbox_r4_rotated.png`, `artifacts/cockpit_lunchbox_r4_shifted.png`
- Auto-Cropped `256×256` Pure-RGB Precursor Pairs: `artifacts/precursor_water_carry.png`, `artifacts/precursor_lunchbox_grasp.png`
- 12-Episode Blind A/B Evaluation Report (In-Domain `fragile_flask_grasp` + Zero-Shot Cross-Object Transfer `fragile_cylinder_grasp`): [`docs/blind_eval_fragile_report.md`](docs/blind_eval_fragile_report.md) & [`docs/blind_eval_fragile_summary.json`](docs/blind_eval_fragile_summary.json)

---

## 5. Running All Automated Tests

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
$env:PYTHONPATH="C:\Users\Nion\.gemini\antigravity\scratch\rua_sim_cockpit"

# 1) Simulation tasks, zero-privileged firewall, WGL thread safety & motion lease tests
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -v sim\tests\test_sim_tasks.py

# 2) De-parameterization linter, DAG splitting/self-healing, HIL-SERL dual buffer & FastAPI Cockpit tests
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -v tests\test_cockpit_and_experience.py
```

---

## 6. Licensing & Attribution
- All project code in `sim/`, `cockpit/`, `experience/`, `tests/`, `run_cockpit.py`, and `demo_progression.py` is 100% original clean-room code with **zero GPL dependencies**.
- Robot model: `google-deepmind/mujoco_menagerie` `franka_emika_panda` (Commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`, **Apache-2.0**, official license preserved at `sim/assets/franka_emika_panda/LICENSE`).
- Physics engine: `mujoco==3.9.0` (**Apache-2.0**).
