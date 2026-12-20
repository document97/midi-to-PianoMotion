"""Coupled 26-DOF spacetime piano hand motion engine (`--hand-engine v2`).

Pure-CPU implementation using NumPy, SciPy O(T) block-banded Cholesky solvers, and
Numba-compiled float64 kinematics kernels dispatched through `performer.nb_pool`.

Modules:
- config.py         : Centralized anatomical bounds, arch presets, coupling weights, and solver parameters.
- biomechanics.py   : Single-source compiled hand-shape energy & exact derivatives (shared by 30 Hz and 60 Hz).
- packs.py          : Typed NamedTuple parameter packs for clean, disk-cached Numba kernel signatures.
- geometry.py       : Smooth Boltzmann pad contact, dynamic white-key neck regions, and thumb CMC coupling.
- kernels.py        : Numba-compiled 6-DOF palm + 5-finger kinematics, hover/contact, capsule distance, and heightfield.
- reach_v2.py       : Rig-calibrated 6-DOF two-finger feasibility, strain, and wrist-envelope tables.
- note_prep.py      : Layer-1 note hygiene, key damping profiles, 128-key depths, B-splines, and stillness weights.
- schedule.py       : Layer-2 contact tracks, unified 3D air-trajectory planner, hover targets, and schedule façade.
- expression.py     : Layer-3 musical phrasing clusters, expression overlays, and 5-archetype hand morphing.
- spacetime_core.py : 30 Hz adaptive C2 B-spline Schur-ALM wrist warm-start and solver dispatch.
- coupled26_eval.py : 60 Hz coupled 26-DOF per-frame Gauss-Newton assembly and matching scalar objective.
- coupled26.py      : 60 Hz block-banded (bw=78, D1+D2+D3) Red-Black parallel spacetime LM solver.
- intro_outro.py    : C3 minimum-snap intro/outro trajectories, 3D full-finger clearance, and V2WristPath.
- bake_fast.py      : Parallel Numba frame baker (FK, arm IK, contact checks, heightfield & capsules).
- driver.py         : End-to-end pipeline orchestrator with closed-loop torso/elbow co-adaptation and slicing.
"""
from pathlib import Path


def _invalidate_stale_numba_cache():
    """Purge stale Numba `.nbc`/`.nbi` caches whenever shared config/biomech/kernel sources change.

    Numba's disk cache hashes only the defining module's own file, so constants or `@njit` helpers
    inlined from `config.py`, `biomechanics.py`, `kernels.py`, `packs.py`, or `note_prep.py` into
    caller modules (`coupled26_eval.py`, `spacetime_core.py`, `coupled26.py`, `bake_fast.py`) would
    otherwise stay stale across edits. Checking mtimes here costs <0.2 ms on cache hits and prevents silent drift.
    """
    pkg_dir = Path(__file__).resolve().parent
    cache_dir = pkg_dir / '__pycache__'
    if not cache_dir.is_dir():
        return
    dep_mtimes = []
    for name in (
        'config.py', 'biomechanics.py', 'kernels.py', 'packs.py', 'note_prep.py', 'coupled26_eval.py',
        '../arm.py', '../checks.py', '../elbows_fast.py',
    ):
        p = (pkg_dir / name).resolve()
        if p.exists():
            dep_mtimes.append(p.stat().st_mtime)
    if not dep_mtimes:
        return
    newest_dep = max(dep_mtimes)
    nbc_files = list(cache_dir.glob('*.nbc'))
    if not nbc_files:
        return
    if any(f.stat().st_mtime < newest_dep for f in nbc_files):
        for pat in ('*.nbc', '*.nbi'):
            for f in cache_dir.glob(pat):
                try:
                    f.unlink()
                except OSError:
                    pass


_invalidate_stale_numba_cache()
