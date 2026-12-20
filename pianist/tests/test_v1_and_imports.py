"""Import hygiene, Blender/V1 no-Numba compatibility, and concurrency-architecture guard tests."""
import ast
import subprocess
import sys
import unittest
from pathlib import Path

PIANIST_ROOT = Path(__file__).resolve().parents[1]


class TestArchitectureAndCompatibility(unittest.TestCase):
    def test_v1_and_blender_modules_import_without_numba(self):
        """Modules loaded by V1 or Blender Python must import cleanly when `numba` is absent."""
        probe = (
            "import sys; sys.modules['numba'] = None; "
            f"sys.path.insert(0, {str(PIANIST_ROOT)!r}); "
            "import performer.arm, performer.torso, performer.torso_fast, "
            "performer.elbows, performer.elbows_fast, performer.elbows_render_fast, "
            "performer.motion, performer.kinematics, performer.pose, performer.posture, "
            "performer.contacts, performer.checks, performer.pipeline, "
            "planner.audio, planner.search; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, '-c', probe],
            capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f'No-numba import failed:\n{proc.stderr}')
        self.assertIn('OK', proc.stdout)

    def test_zero_openmp_prange_in_compiled_modules(self):
        """Enforce single shared `nb_pool` threading (no `parallel=True` / `prange` OpenMP runtimes)."""
        targets = list((PIANIST_ROOT / 'performer' / 'livelier_faster_rewrite').glob('*.py')) + [
            PIANIST_ROOT / 'performer' / 'torso_fast.py',
            PIANIST_ROOT / 'performer' / 'elbows_fast.py',
            PIANIST_ROOT / 'planner' / 'audio.py',
        ]
        for path in targets:
            src = path.read_text(encoding='utf-8')
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id == 'prange':
                    self.fail(f'Found OpenMP prange in {path.name}:{node.lineno}; use performer.nb_pool instead.')
                if isinstance(node, ast.keyword) and node.arg == 'parallel':
                    if isinstance(node.value, ast.Constant) and node.value.value is True:
                        self.fail(f'Found parallel=True in {path.name}:{node.lineno}; use performer.nb_pool instead.')

    def test_livelier_faster_rewrite_kernel_signatures_bounded(self):
        """Guard against regression back to 50+ flat-argument `@njit` signatures."""
        max_allowed_args = 24
        targets = list((PIANIST_ROOT / 'performer' / 'livelier_faster_rewrite').glob('*.py')) + [
            PIANIST_ROOT / 'performer' / 'torso_fast.py',
            PIANIST_ROOT / 'performer' / 'elbows_fast.py',
        ]
        for path in targets:
            src = path.read_text(encoding='utf-8')
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    is_njit = any(
                        (isinstance(d, ast.Name) and d.id == 'njit')
                        or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == 'njit')
                        for d in node.decorator_list
                    )
                    if is_njit:
                        n_args = len(node.args.args)
                        self.assertLessEqual(
                            n_args, max_allowed_args,
                            msg=f'{path.name}:{node.name} has {n_args} args (limit {max_allowed_args}); pack into NamedTuple.',
                        )


if __name__ == '__main__':
    unittest.main()
