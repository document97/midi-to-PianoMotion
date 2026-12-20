"""Unit tests for the standalone Blender -> UE 5.6 exporter helpers and isolation guardrails."""
import ast
import tempfile
import unittest
from pathlib import Path

from ue56_export.bone_names import (
    MMD_TO_UE_BONES,
    MMD_TO_UE_MORPHS,
    build_bone_name_map,
    build_unique_ascii_map,
    sanitize_ascii,
)
from ue56_export.ue56_script_gen import write_ue56_import_script, write_ue56_readme

UE_DIR = Path(__file__).resolve().parents[1] / 'ue56_export'


class TestUE56Export(unittest.TestCase):
    def test_sanitize_and_bone_name_mapping_bijective_ascii(self):
        """Bone name mapping is bijective, reserves `root`, and produces pure UE-safe ASCII."""
        sample_bones = [
            'root', 'Root', '腰', '上半身', '左手首', '右手首',
            '左親指０', '右小指３', '左足D', 'カスタム骨A', 'カスタム骨B', '123bone',
        ]
        bmap = build_bone_name_map(sample_bones, ascii_bones=True)
        self.assertEqual(len(bmap), len(sample_bones))
        # Bijective (no collisions) and `root` reserved for unified origin bone
        vals = list(bmap.values())
        self.assertEqual(len(set(vals)), len(vals))
        self.assertNotIn('root', vals)
        for v in vals:
            self.assertTrue(v.isascii(), msg=f'Non-ASCII bone name: {v!r}')
        self.assertEqual(bmap['腰'], MMD_TO_UE_BONES['腰'])
        self.assertEqual(bmap['左手首'], 'hand_l')
        self.assertEqual(bmap['右手首'], 'hand_r')

        # Morph map translates Japanese facial shape keys cleanly
        mmap = build_unique_ascii_map(['まばたき', '笑い', '独自表情'], prefix='Morph', overrides=MMD_TO_UE_MORPHS)
        self.assertEqual(mmap['まばたき'], 'Blink')
        self.assertEqual(mmap['笑い'], 'Blink_Smile')
        self.assertTrue(all(v.isascii() for v in mmap.values()))
        self.assertTrue(sanitize_ascii('【芙宁娜】_AMA').isascii())

    def test_generated_ue56_import_script_and_readme_valid(self):
        """Generated ue56_import.py parses cleanly via AST and README_UE56.md references manifest files."""
        manifest = {
            'export_name': 'AMA_Test',
            'fps': 60,
            'frame_count': 361,
            'duration_s': 6.0,
            'mode': 'skeletal',
            'non_armature_deform_modifiers': ['skin:Cloth(CLOTH)'],
            'files': {
                'character_sk_fbx': 'character/SK_AMA_Test.fbx',
                'character_as_fbx': 'character/AS_AMA_Test.fbx',
                'character_abc': None,
                'piano_sk_fbx': 'piano/SK_Piano.fbx',
                'piano_as_fbx': 'piano/AS_Piano_AMA_Test.fbx',
                'props_fbx': 'props/SM_Bench_Props.fbx',
                'cameras_fbx': None,
                'audio_wav': 'audio/performance.wav',
                'bone_map_json': 'bone_map.json',
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            py_path = write_ue56_import_script(out)
            md_path = write_ue56_readme(out, manifest)
            src = py_path.read_text(encoding='utf-8')
            ast.parse(src, filename=str(py_path))
            self.assertIn('InterchangeManager', src)
            self.assertIn('InterchangeGenericAssetsPipeline', src)
            self.assertIn('LevelSequence', src)
            md = md_path.read_text(encoding='utf-8')
            self.assertIn('ue56_import.py', md)
            self.assertIn('SK_Piano.fbx', md)
            self.assertIn('--mode both', md)  # warns about non-armature deform modifier

    def test_ue56_exporter_strictly_isolated_and_read_only(self):
        """UE 5.6 exporter never saves/modifies .blend files or imports performer/planner modules."""
        for py in sorted(UE_DIR.glob('*.py')):
            src = py.read_text(encoding='utf-8')
            tree = ast.parse(src, filename=str(py))
            self.assertNotIn('save_mainfile', src, msg=f'{py.name} must never overwrite source .blend')
            self.assertNotIn('save_as_mainfile', src, msg=f'{py.name} must never write .blend')
            self.assertNotIn('save_userpref', src, msg=f'{py.name} must never alter Blender preferences')
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith(('performer', 'planner', 'midi_input')),
                            msg=f'{py.name} imports solver module {alias.name}',
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith(('performer', 'planner', 'midi_input')),
                        msg=f'{py.name} imports from solver module {node.module}',
                    )


if __name__ == '__main__':
    unittest.main()
