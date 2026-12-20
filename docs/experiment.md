# Experiment Framework

**File:** `src/experiment/experiment_main.py`

## Task sequence

```mermaid
flowchart TD
    A["Tobii Calibration"] --> B["Visual Search Task<br/>(baseline cognitive measure)"]
    B --> C["Multi-Object Tracking Task<br/>(baseline cognitive measure)"]
    C --> D["Tutorial<br/>(single-room practice)"]
    D --> E["Main SAR Game<br/>(primary task, with LLM assistant)"]
    E --> F["SART Survey<br/>(situation awareness)"]
    F --> G["NASA-TLX Survey<br/>(perceived workload)"]
```

## Data collection

Every frame during the main game is recorded as a `SARGameTrial` object streamed via LSL (Lab Streaming Layer):

- Everything in `gui.observation()`: the env observation, the participant's state (action, reward, total reward, time left, events, LLM response), and `llm_pending`
- `llm_model`, `llm_provider` and `trial_id`
- Eye gaze coordinates (via Tobii LSL bridge), as a separate stream

Not recorded by default: the LLM prompt, its timing and errors (wrap your client in `RecordingLLMClient` to keep them), and participant ID or task order (these live in the `ixp` recorder's participant info, not in the game stream).

This enables full post-hoc replay and analysis without re-running the experiment.

## Eye-tracking integration

**Package:** [`ixp`](https://github.com/iHuman-Lab/ixp) (our laboratory's open-source experiment framework) + `tobii-research`. Install them with `pip install -e ".[experiment]"` and `pip install git+https://github.com/iHuman-Lab/ixp.git`. The `mosaic` package and its tests do not need them.

- `TobiiEyeTracker` is initialized and calibrated before the experiment begins
- Optional recalibration between tasks
- Gaze data is streamed in sync with game state via LSL
- Area of Interest (AOI) analysis can be run post-hoc using recorded gaze + frame data

The game can run without a Tobii device; eye-tracking is automatically skipped if the hardware is not detected.

## Replay system

**File:** `src/experiment/replay.py`

Reads a JSON-encoded LSL recording and replays the session in a Pygame window.

```bash
PYTHONPATH=src python -m experiment.replay --file <recording.json>
```

**Playback controls:**

| Key | Action |
| --- | --- |
| `Space` | Pause / resume |
| `←` | Step back one frame |
| `→` | Step forward one frame |
| `ESC` | Quit |

The replay reconstructs each frame from the encoded `grid` field in the recording — no environment re-execution required.

## This study's tuning

`experiment/` wires study-specific behavior on top of `mosaic`'s neutral defaults:

- `experiment.placers.LavaRiskVictimPlacer` — this study's health/decay tuning for victim placement.
- `experiment.pacing.TunedPickupVictimEnv` — this study's pacing formula, passed as `env_cls` to `build_sar_env()`.
- `experiment.game.SARGame` — the task that streams `SARGameTrial` records via LSL, wiring the tuned placers and pacing into `mosaic`'s injection points.
