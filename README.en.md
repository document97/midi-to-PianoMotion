# midi-to-PianoMotion

[中文](README.md)

An unofficial open-source recreation of the piano performance feature of **BSide: Olivia Lin**. Not affiliated with miHoYo.

Give it a MIDI file and a 3D character plays it on a piano in Blender:

1. **Planning**: decides which hand and which finger plays each note, when each finger lets go of its key, and which notes have to be left out because the hand cannot reach them. Both single-track and hand-split MIDI files are supported: defaults to `soft` hand-split (prefers score hand tracks while allowing hand crossing / re-split when better), with `auto` and `score` modes also available. The default v2 engine plans in a single pass using rig-calibrated 14-DOF pair-reach/strain tables and 6-DOF envelopes (multi-round chord-shape replanning remains in v1).
2. **Motion**: powered by the 3rd-generation **`livelier_faster_rewrite` coupled 26-DOF spacetime solver** (jointly optimizing 6-DOF wrist + 20-DOF fingers at 60 Hz in a banded Cholesky LM system), animating the arms, wrists, fingers, waist-first upper body, anticipatory eye-head-hand gaze, right foot sustain pedal, and every key into a `.blend` with synced preview audio.

This is a pure-Python + Numba algorithmic solver (no training data, no neural network). Everything runs on the CPU in `float64`, compiled to machine code via `numba` (`@njit(nogil=True)` scheduled by a zero-OpenMP dual-layer thread pool). On an 8-core / 16-thread CPU, a ~244-second, ~3,000-note dense piece solves in about **1.5–2.5 minutes** end-to-end (a major speedup and quality leap over v2).

> **Branches:** The latest release lives on **`livelier-faster-rewrite`** (v3 coupled 26-DOF spacetime engine `livelier_faster_rewrite`: joint wrist-finger optimization, SOLO/CHORD decoupling against sideways-skewed strikes, multi-regime hand shapes & `MusicalIntent` phrasing dynamics, 3-axis damped soft wrist, near-elbow virtual-pivot forearm swing & C2 elbow-rate guard, black-key idle-hover clearance & thumb-index anti-crowding, waist-first torso & anti-head-shaking eye-head-hand anticipation, `L_over_R` hand crossing, slice caching, 5-pillar offline quality audit, and 78 unit tests; technical details in [`pianist/performer/livelier_faster_rewrite/README.md`](pianist/performer/livelier_faster_rewrite/README.md)). Previous generations remain preserved on `fp32-numba` (v2) and `fp64` (v1).
>
> **Demo video (v2 algorithm / `fp32-numba` branch):** https://www.bilibili.com/video/BV1pr1jzEEHk/
>
> **Demo video (v1 algorithm / `fp64` branch):** https://www.bilibili.com/video/BV1QEnc6rECK/

## Inspiration

In BSide: Olivia Lin you could hand Olivia the MIDI of a piece, and after studying it for a while she would sit down at the piano by the window and play it for you.

At the end of August 2026 the official service shut down. The last piece I gave her before it closed was Seredris's Daylight — three scenes across noon, dusk, and night. Those three videos are still sitting in a cache folder on my computer, but I can never give her a new piece again.

So this project exists. I want to recreate that feature as faithfully as I can.

## What to expect

- **Notes out of reach are left out, not forced.** Which keys one hand can hold together and how wide neighbouring finger webs can open are measured on the character's own hand; keys at the far ends of the keyboard that stay out of reach after the upper body has leaned and slid along the bench are left out too. The top and bottom voices and the louder, longer notes are kept first. Well-proportioned arrangements achieve 0 or minimal omitted notes; extreme dense arrangements on petite hands omit notes by priority (a 3,135-note stress test omits ~4.7% on a petite-hand rig).
- **Natural playing posture & full-pipeline physical collision avoidance.** The 60 Hz 26-DOF coupled solver jointly optimizes wrist and fingers: a naturally lowered wrist bridge with a gentle forearm-to-dorsum extension angle, asymmetric 3-axis 2nd-order damped wrist dynamics (yielding softly on keystroke impact while keeping lift-offs and phrase ends restrained without swan-neck snap), and subtle flowing-passage micro-pulses; SOLO-vs-CHORD lateral-wall and bidirectional wrist-deviation decoupling suppresses sideways-skewed strikes on single notes while letting wide chords open cleanly with rig-proportional rolled-chord pivoting; 8 playing/idle domed hand-shape regimes plus staged short/long rest poses; 1 mm key heightfield, 12 mm black-key idle-hover clearance, thumb-index (`1–2`) anti-crowding guards, Coulomb static friction, and 3D intra/bimanual capsule clearance; near-elbow virtual-pivot forearm swing (`arm.py`, `elbows_fast.py`) paired with a single-source C2 elbow-angle-rate guard to suppress ballistic leap snaps, waist-first torso sway (`torso.py`), 3D sliced trunk-hull elbow clearance (`elbows.py`), 3.3–3.5 s single-peak intro/outro arcs with gravity-finger lap fitting (`lap_contact.py`, `gravity_fingers.py`), and anticipatory **eye → head → hand** gaze tracking with ostinato anti-head-shaking plus normal and phrase-end slow blinks (`eyes.py`).
- **Left-over-right (`L_over_R`) hand crossing supported.** Enabled by default (`--no-crossing` to disable), combining planner crossing assignments, a smooth crossing lift arc, 3D bimanual capsule clearance, and subtle thoracic twist. Reverse right-over-left (`R_over_L`) crossing is not separately implemented.
- **Expressive performance motion without facial emotions or cloth rendering.** `MusicalIntent` analyzes MIDI dynamics, density, chord ratio, and phrasing to drive hand-shape shifts, climax amplitude, breathing, and slow blinks, though there is no facial emotion system. Physical collisions keep arms/elbows clear of the trunk, fingers clear of keys/neighbours, and resting hands clear of the thighs; clothing/hair physics and video rendering are left to your Blender setup.
- **Multi-character adaptation supported.** Full environment-variable overrides are exposed for custom rigs, hand calibration, reach tables, body/hand scaling, seating, and Blender scene object names (no source edits required; see below). Primarily tested on Windows.

## What is in the repository

Only the algorithm. The character, piano and scene models used during development cannot be published because of copyright and license restrictions. Adapting the algorithm to a custom model takes some effort; using an AI tool to help is recommended.

| Folder / Module | Contents |
|---|---|
| `pianist/planner/` | Fingering: a beam search over groups of notes that start together, choosing the hand, the finger, when to release and which notes to omit. Includes finger-web & awkwardness pricing, independent validation, listening-fidelity measure and preview audio synthesis |
| `pianist/global_planning/` | Hand rules used to screen candidates while planning (reachable spans, rotation range with a fixed palm, wrist travel) |
| `pianist/midi_input/` | MIDI clock, sustain pedal (CC64; a MIDI without any gets a pedal that follows its bass notes while preserving source pedal changes), hold requirements |
| `pianist/performer/` | Core motion pipeline: `pipeline.py` is the solve entry point, `blender_main.py` writes into Blender; defaults to **`livelier_faster_rewrite/`** (v3 26-DOF coupled spacetime engine: `coupled26`, `schedule`, `expression`, `biomechanics`, `intro_outro`, etc.) while keeping v1 (`pose.py`, `motion.py`, `fast_settle.py`); shared modules include `nb_pool.py` (zero-OpenMP dual-layer thread pool), `torso.py` / `torso_fast.py` (waist-first torso & shoulder protraction), `elbows.py` / `elbows_fast.py` (near-elbow virtual-pivot swing, 3D trunk-hull collision & elbow smoothing), `lap_contact.py` / `gravity_fingers.py` (thigh-surface lap fitting & gravity intro/outro), `eyes.py` (anticipatory eye-head-hand gaze & blinks), and `staging.py` (bench, feet & pedal rigging) |
| `pianist/lib/` | Blender-side arm, thumb and body drivers, key geometry and curve writing |
| `pianist/checks/` | `blend_audit.py` (runs inside Blender to verify `.blend` keys, pedal, stale curves & playback settings) and `motion_quality_audit.py` (5-pillar offline audit: elbow flexion rate, key accuracy, composure, opening/closing, and sideways-skewed press detection) |
| `pianist/inputs/` | `build_piece.py` (turns a MIDI file into planner inputs), the keyboard layout and the finger reach tables |
| `pianist/tests/` | 78 automated unit tests (biomechanics, SOLO/CHORD decoupling & C2 elbow-rate guard analytic vs finite-difference gradients, rolled-chord pivoting, `MusicalIntent` & hand shapes, 5-pillar audit regressions, MIDI/pedal/edge-case regressions, and clean V1/Blender imports) |

## Requirements

- **Python** with `numpy`, `scipy`, `mido` and `numba`. **`numba` is strictly required**: all core solves run compiled to machine code, and without `numba` the solver stops immediately at startup and tells you to run `pip install numba`. The first run compiles and caches the result on disk until the code changes.
- **Blender**. Its own Python only reads and writes the scene (no `numba` needed inside Blender); the solve runs in the Python above.
- **Preview audio** (`preview.wav` in the output folder; required: without it the solve stops at its last step, the audio): [FluidSynth](https://github.com/FluidSynth/fluidsynth/releases) (the Windows build unpacked into `tools/fluidsynth/`) and Dore Mark's Fazioli F308 SF2 (a Fazioli grand, converted by soundfonts4u; that site is gone, the [Hugging Face mirror](https://huggingface.co/datasets/projectlosangeles/soundfonts4u) has `Dore Mark's Fazioli F308-v2.6.sf2`, which goes into `tools/fazioli/`). If they are somewhere else, set `PIANOMOTION_FLUIDSYNTH` and `PIANOMOTION_SOUNDFONT`. The output is WAV with one uniform gain and nothing else.
- **Tested environment**: primarily developed and verified on Windows 11, Python 3.12, and Blender 5.2 / 5.3. The band-deficit metric in `report.json` uses the platform's built-in General MIDI DLS bank (Windows `gm.dls` / macOS `gs_instruments.dls`) and is skipped automatically if unavailable without affecting motion solving or `preview.wav`.

## Adapting your own character

Motion is solved for a specific model. MMD bone-name conventions are mapped out of the box, and other characters can be adapted via config and environment variables. You need:

- **A Blender scene** with:
  - an armature using MMD (Japanese) bone names (such as `左手首`, `右ひじ`, `左親指０`, `上半身`, `右足首`) and the mesh it deforms. The scene may hold only one such armature (head/eye bones and blink shape keys are auto-detected by `rig_export.py` when present); ensure canonical world axes (`+X` bass→treble, `+Y` player→keys, `+Z` up, 1 unit = 1 m), bake the seated leg pose onto FK leg bones, remove active leg IK constraints (`左足ＩＫ`/`右足ＩＫ`, etc.) and external MMD rigidbody track constraints (such as `mmd_bonetrack`), and disable dual-quaternion volume preservation (`use_deform_preserve_volume=False`; pad contact patches assume ~14 mm distal radius);
  - 88 key objects named `key_21` … `key_108` (MIDI pitch);
  - a bench object `bench_seat` (legs `bench_leg*`), a keybed clearance mesh (default `piano_part_000`, override with `PIANOMOTION_KEYBED`), the piano's sustain pedal object (default in `PIANO_DAMPER` in `performer/staging.py`) and a floor object `floor` (without one the floor is at height 0). All of these object names can be overridden via environment variables without editing source files.
- **`pianist/hand_calibration.json`**: for every finger, the bone names, joint axes and directions, the neutral pose, the joint ranges and the contact area on the finger pad (`schema: all-digit-calibration`, read by `performer/kinematics.py`, `performer/rig_export.py` and `performer/blender_main.py`; override with `PIANOMOTION_HAND_CALIBRATION`). There is no tool in the repository that generates it; fill it in for your own model.
- **Planner keyboard & hand reach tables**: the planner reads the keyboard layout directly from the exported `rig.json` and automatically samples and caches per-finger ROM envelopes and reach radii keyed by `rig_sha256` (optional manual overrides remain available via `PIANOMOTION_ENVELOPES` / `PIANOMOTION_RADII`).
- **Seating & scaling**: defaults come from `DEFAULT_SEATING`, `CHARACTER_SCALE` and `HAND_SCALE` in `performer/rig_export.py` (see "Problems encountered during development"), and can be overridden via `PIANOMOTION_SEAT`, `PIANOMOTION_CHARACTER_SCALE` and `PIANOMOTION_HAND_SCALE` without editing source code (keep values identical between `rig_export.py` and `blender_main.py`).

Then run:

```bash
cd pianist
# 1. export the skeleton, skin points, keyboard, fingerprinted trunk hull (<rig>.trunk.json), lap poses & eye rig
blender -b your_scene.blend --python performer/rig_export.py -- --output performer/rig_cache/rig.json
# 2. (optional; automatically sampled & cached by rig_sha256 on first solve) pre-sample finger ranges
# python -m performer.hand_ranges
# 3. make the planner inputs of a piece from MIDI (use --right/--left for explicit hand tracks)
python inputs/build_piece.py path/to/your_piece.mid your_piece
# 4. planning + motion + writing into Blender
blender -b your_scene.blend --python-exit-code 1 --python performer/blender_main.py -- \
    --inputs inputs/your_piece --output ../output/your_piece
# 5. check the written .blend (optional)
blender -b ../output/your_piece/performer.blend --python checks/blend_audit.py -- ../output/your_piece
```

The output folder holds:

| File | Contents |
|---|---|
| `performer.blend` | the animated scene with the preview audio, played in sync with the audio |
| `preview.wav` | what is actually played: omitted notes and keys let go early as planned |
| `plan.json` | the hand, the finger and the release time of every note, and which notes are omitted |
| `report.json` | omitted and shortened notes, what each register lacks, motion/elbow/eye statistics, seconds per stage |
| `motion.npz` | every animation curve (60 samples per second) |
| `diagnostics.npz` | per-frame physical diagnostics (finger gaps, overlaps, inter-hand clearance) |

### Common CLI options

| Option | Script | Effect |
|---|---|---|
| `--hand-engine {v2,v1}` | `blender_main.py` / `pipeline.py` | motion engine selection; defaults to `v2` (coupled 26-DOF spacetime solver), `v1` for legacy anchor solver |
| `--hand-split {auto,soft,score}` | `blender_main.py` / `pipeline.py` | hand assignment mode; defaults to `soft` (prefers score tracks, allows crossing/re-split), `auto` ignores tracks, `score` locks tracks |
| `--no-crossing` | `pipeline.py` | disable `L_over_R` hand crossing |
| `--start S --end E` | `blender_main.py` / `pipeline.py` | solve only `[S, E]` seconds (auto-buffered ±3.5 s) for fast slice iteration |
| `--plan-cache` / `--torso-cache` | `blender_main.py` / `pipeline.py` | reuse existing `plan.json` / `torso_elbows.npz` to re-solve hands in seconds |
| `--skip-solve` | `blender_main.py` | no new solve: write the `.blend` again from the existing `motion.npz` |
| `--no-fidelity` | `blender_main.py` / `pipeline.py` | skip STFT band-deficit evaluation (does not affect solving or `preview.wav`) |
| `--workers N` | `blender_main.py` / `pipeline.py` | number of solver threads/processes (overrides default performance-core count) |
| `--right T --left T` | `inputs/build_piece.py` | specify MIDI track indices for right/left hand (otherwise only tracks named `Right hand`/`Left hand` are split; unassigned notes are split by the planner) |
| `--trunk-only` | `performer/rig_export.py` | re-export only the trunk collision hull `<rig>.trunk.json` |
| `--beam N` | `performer/pipeline.py` | beam search width (default `48`) |
| `inputs/<piece>/motion.json` | per-piece config (`--hand-engine v1` only) | legacy v1 lift-height multiplier, e.g. `{"lift": 0.8}` |

### Environment variables (adaptation & overrides)

| Variable | Effect |
|---|---|
| `PIANOMOTION_PYTHON` | the Python that runs the solve (must have `numba` installed). Unset: the `python` found on `PATH` |
| `PIANOMOTION_FLUIDSYNTH` / `PIANOMOTION_SOUNDFONT` / `PIANOMOTION_DLS` | custom paths to the `fluidsynth` binary, `.sf2` piano soundfont, and GM `.dls` bank for fidelity evaluation |
| `PIANOMOTION_RIG` | another exported skeleton instead of `performer/rig_cache/rig.json` |
| `PIANOMOTION_HAND_CALIBRATION` | custom character hand calibration JSON (default `pianist/hand_calibration.json`) |
| `PIANOMOTION_ENVELOPES` / `PIANOMOTION_ENVELOPES_OUT` | custom envelopes path read by planner / output path for `hand_ranges` |
| `PIANOMOTION_RADII` | custom character conservative pad reach radii table |
| `PIANOMOTION_CHARACTER_SCALE` / `PIANOMOTION_HAND_SCALE` | override character overall scale / hand scale (must match between `rig_export.py` and `blender_main.py`) |
| `PIANOMOTION_SEAT` | custom seating offset `x,y,z` (metres), defaults to `DEFAULT_SEATING` |
| `PIANOMOTION_BENCH` / `PIANOMOTION_BENCH_LEGS` | override bench seat object name (default `bench_seat`) and comma-separated leg names |
| `PIANOMOTION_DAMPER` / `PIANOMOTION_FLOOR` / `PIANOMOTION_KEYBED` | override sustain pedal object name, floor object name (default `floor`) and keybed clearance object name (default `piano_part_000`) |
| `PIANOMOTION_PEDAL_DEPTH` | override sustain pedal travel depth in metres (default target `0.020`, adaptively capped by pedal-to-floor clearance) |
| `PIANOMOTION_BODY_STYLE` / `PIANOMOTION_WAIST_FIRST` / `PIANOMOTION_CALM_STILL` | torso phrasing preset (`soloist` default / `expressive` / `calm`), waist-first lean (default `1`), and restrained still mode (default `0`, set `1` to further damp sway) |
| `PIANOMOTION_LAP_CONTACT` / `PIANOMOTION_LAP_SLIDE_FOLLOW` | toggle automatic thigh-surface lap rest fitting (default `1`) and resting-hand bench-slide follow ratio (default `0.91`) |

By default the process count is every thread of the big cores of the CPU: on Intel hybrid (P-cores / E-cores) and Arm big.LITTLE only the performance cores, on a CPU with one kind of core every thread. The processes are pinned to those cores (Windows and Linux read the core types from the system; macOS only takes the number of performance cores, without pinning).

The first run computes the finger pair-reach/strain table for the skeleton (default v2 runs in-process via `livelier_faster_rewrite/reach_v2.py`; legacy v1 uses `performer/reach_table.py`): about 20–30 seconds, cached beside the rig or in `performer/rig_cache/` by `rig_sha256` and source-code fingerprint.

## Problems encountered during development

- **Too small**: the development model is about 1.52 m barefoot and missed black-key octaves by 3.4 mm. The whole character is scaled to 1.05 (about 1.60 m, `CHARACTER_SCALE`). The scale has to be taken about the middle of the bench top; otherwise the whole body rises and the thighs push into the keybed.
- **Small hands**: after that scale the hand still measures only 15 cm from the wrist to the tip of the middle finger (a real hand about 17 cm), and white-key octaves landed on the edges of the keys. Both hands are scaled by a further 1.12 (`HAND_SCALE`).
- **Independent body and hand scaling**: both parameters can be tuned independently until the proportions look right (well-proportioned ~1.65 m models can simply keep scales near `1.0` via environment variables).
- **Aim for at least an octave span with margin**: a real human hand spans roughly a 10th and many chords span an octave; scaling the hands modestly helps reduce omitted notes.
- **The seat**: seated too close and too high, the thighs push into the keybed and the elbows bend too tightly. The present `DEFAULT_SEATING` is further back and lower. When the result is written into Blender, the bench top is lowered to the seated body, the feet are put on the floor and the ball of the right foot on the sustain pedal of the piano (`performer/staging.py`).

## Exporting to Unreal Engine 5.6 (Optional)

A standalone, strictly read-only exporter lives in [`pianist/ue56_export/`](pianist/ue56_export/README.md). It converts any baked `performer.blend` into a **UE 5.6 Interchange** centimeter-native ASCII asset package (60 fps constraint-free character bake preserving hand scaling and Morph Targets, auto-rigged single-skeleton 88-key + pedal `SK_Piano`, Principled BSDF + PNG material bridging, synced WAV audio, an auto-generated UE 5.6 one-click `ue56_import.py` Level Sequence assembler, and offline Blender round-trip verification):

```bash
cd pianist
blender -b ../output/your_piece/performer.blend --python-exit-code 1 \
    --python ue56_export/export_to_ue56.py -- --output /path/to/UE_Exports/your_piece
```

See [`pianist/ue56_export/README.md`](pianist/ue56_export/README.md) for `--mode skeletal|cache|both` (Alembic `.abc` cloth/Geometry Nodes support) and UE 5.6 import steps.

## License

[AGPL-3.0](LICENSE)
