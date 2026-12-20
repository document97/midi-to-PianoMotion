"""The planner's per-finger wrist windows, sampled from the rig the motion is solved with.

python -m performer.hand_ranges   (cwd: pianist) -> inputs/instrument/pad_rom_envelopes.json

For each hand and finger: the sideways (keyboard x) offset of the pad's contact point from the wrist over every
pose the pose solver may use -- each finger value on a grid over the rig's own bounds, the palm turned over
pose.YAW_BOUNDS and rolled over pose.ROLL_BOUNDS. The planner puts the wrist within [key - high_x, key - low_x]
for a finger on a key, so a chord the rig can hold (reach_table) always has a wrist position. The extremes are
found on a grid (every bound included) and then refined by a bounded optimisation over the four values, yaw and roll.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .kinematics import DIGITS, Rig
from .pose import RELAXED, ROLL_BOUNDS, YAW_BOUNDS, hand_solvers

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'inputs' / 'instrument' / 'pad_rom_envelopes.json'
VALUE_STEPS = 9            # grid points per finger value, bounds included
YAW_STEPS, ROLL_STEPS = 5, 3


def sample_tables(rig_path):
    """Sample both per-finger sideways wrist windows (``envelopes``) and conservative pad-to-wrist reach
    ``radii`` over the rig's own finger/palm pose grid in one pass."""
    rig = Rig(rig_path)
    solvers = hand_solvers(rig)
    palms = {h: [s.palm(s.neutral, yaw, roll) for yaw in np.linspace(*YAW_BOUNDS, YAW_STEPS)
                 for roll in np.linspace(*ROLL_BOUNDS, ROLL_STEPS)] for h, s in solvers.items()}
    envelopes, radii = {}, {}
    for h, s in solvers.items():
        envelopes[h], radii[h] = {}, {}
        for d in DIGITS:
            finger = rig.fingers[h][d]
            axes = [np.linspace(lo, hi, VALUE_STEPS) for lo, hi in zip(finger.lower, finger.upper)]
            values = {k: RELAXED[k] for k in DIGITS}
            offsets = np.empty((VALUE_STEPS,) * 4 + (len(palms[h]),))
            best_r = 0.
            for index in itertools.product(range(VALUE_STEPS), repeat=4):
                values[d] = np.array([axes[k][i] for k, i in enumerate(index)])
                local = s.local_pad(d, values)
                for p, palm in enumerate(palms[h]):
                    pt = s.contact_point((palm @ local)[:3].T)
                    diff = pt - s.neutral
                    offsets[index + (p,)] = diff[0]
                    r = float(np.linalg.norm(diff))
                    if r > best_r:
                        best_r = r
            lower = np.r_[finger.lower, YAW_BOUNDS[0], ROLL_BOUNDS[0]]
            upper = np.r_[finger.upper, YAW_BOUNDS[1], ROLL_BOUNDS[1]]

            def offset(x):
                values[d] = x[:4]
                return s.contact_point(s.pad_world(d, values, s.palm(s.neutral, x[4], x[5])))[0] - s.neutral[0]

            def extreme(sign):
                *index, p = np.unravel_index(np.argmin(sign * offsets), offsets.shape)
                yaw, roll = np.linspace(*YAW_BOUNDS, YAW_STEPS)[p // ROLL_STEPS], np.linspace(*ROLL_BOUNDS, ROLL_STEPS)[p % ROLL_STEPS]
                x0 = np.r_[[axes[k][i] for k, i in enumerate(index)], yaw, roll]
                best = minimize(lambda x: sign * offset(x), x0, bounds=list(zip(lower, upper)), method='L-BFGS-B')
                return min(float((sign * offsets).min()), float(best.fun)) * sign

            envelopes[h][str(d)] = dict(low_x=extreme(1.), high_x=extreme(-1.),
                                        sampled_low_x=float(offsets.min()), sampled_high_x=float(offsets.max()))
            radii[h][str(d)] = best_r
    return envelopes, radii


def sample(rig_path):
    return sample_tables(rig_path)[0]


def load_or_compute_tables(rig_path):
    """Cached ``(envelopes, radii)`` sampled directly from ``rig_path`` (keyed on rig + tool sha256)."""
    rig_path = Path(rig_path).resolve()
    rig_sha = hashlib.sha256(rig_path.read_bytes()).hexdigest()
    h_code = hashlib.sha256()
    for fname in ('hand_ranges.py', 'kinematics.py', 'pose.py', 'arm.py', 'coherence.py'):
        h_code.update((Path(__file__).parent / fname).read_bytes())
    code_sha = h_code.hexdigest()
    cache = rig_path.parent / f'hand_tables_{rig_sha[:12]}_{code_sha[:8]}.json'
    if cache.is_file():
        data = json.loads(cache.read_text(encoding='utf-8'))
        if data.get('rig_sha256') == rig_sha and data.get('tool_sha256') == code_sha:
            return data['envelopes'], data['radii']
    envelopes, radii = sample_tables(rig_path)
    out = dict(schema='pad-rom-and-radii', rig=rig_path.name, rig_sha256=rig_sha, tool_sha256=code_sha,
               envelopes=envelopes, radii=radii,
               grid=dict(value_steps=VALUE_STEPS, yaw_steps=YAW_STEPS, roll_steps=ROLL_STEPS))
    cache.write_text(json.dumps(out, indent=2), encoding='utf-8')
    return envelopes, radii


def main():
    from .pipeline import RIG
    envelopes = sample(RIG)
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out = dict(schema='pad-rom-envelopes', envelopes=envelopes,
               interpretation='Pad contact point x minus wrist x over the rig finger bounds, palm yaw over '
                              f'{list(YAW_BOUNDS)} deg and roll over {list(ROLL_BOUNDS)} deg: grid extremes refined by '
                              'bounded optimisation (sampled_* are the grid values).',
               rig=str(Path(RIG).name), rig_sha256=hashlib.sha256(Path(RIG).read_bytes()).hexdigest(), tool_sha256=code,
               grid=dict(value_steps=VALUE_STEPS, yaw_steps=YAW_STEPS, roll_steps=ROLL_STEPS))
    out_path = Path(os.environ.get('PIANOMOTION_ENVELOPES_OUT') or os.environ.get('PIANOMOTION_ENVELOPES') or OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    for h in 'LR':
        print(h, {d: (round(e['low_x'] * 1000, 1), round(e['high_x'] * 1000, 1)) for d, e in envelopes[h].items()})
    print('written', out_path)


if __name__ == '__main__':
    main()
