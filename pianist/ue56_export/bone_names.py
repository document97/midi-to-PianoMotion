"""ASCII/English naming and MMD-to-UE standard bone mapping utilities."""
from __future__ import annotations

import hashlib
import re

# Standard MMD Japanese bone names -> UE5-friendly ASCII bone names.
# Covers core body, spine, head/eyes, arms, 5 fingers x 3 joints, and legs.
MMD_TO_UE_BONES: dict[str, str] = {
    '全ての親': 'mmd_root_all',
    'センター': 'mmd_center',
    'グルーブ': 'mmd_groove',
    '腰': 'pelvis',
    '下半身': 'lower_body',
    '上半身': 'spine_01',
    '上半身2': 'spine_02',
    '上半身3': 'spine_03',
    '首': 'neck_01',
    '頭': 'head',
    '左目': 'eye_l',
    '右目': 'eye_r',
    '両目': 'eyes_ctrl',
    # Left arm & hand
    '左肩P': 'clavicle_p_l',
    '左肩': 'clavicle_l',
    '左肩C': 'clavicle_c_l',
    '左腕': 'upperarm_l',
    '左腕捩': 'upperarm_twist_01_l',
    '左ひじ': 'lowerarm_l',
    '左手捩': 'lowerarm_twist_01_l',
    '左手首': 'hand_l',
    '左親指０': 'thumb_01_l',
    '左親指１': 'thumb_02_l',
    '左親指２': 'thumb_03_l',
    '左人指１': 'index_01_l',
    '左人指２': 'index_02_l',
    '左人指３': 'index_03_l',
    '左中指１': 'middle_01_l',
    '左中指２': 'middle_02_l',
    '左中指３': 'middle_03_l',
    '左薬指１': 'ring_01_l',
    '左薬指２': 'ring_02_l',
    '左薬指３': 'ring_03_l',
    '左小指１': 'pinky_01_l',
    '左小指２': 'pinky_02_l',
    '左小指３': 'pinky_03_l',
    # Right arm & hand
    '右肩P': 'clavicle_p_r',
    '右肩': 'clavicle_r',
    '右肩C': 'clavicle_c_r',
    '右腕': 'upperarm_r',
    '右腕捩': 'upperarm_twist_01_r',
    '右ひじ': 'lowerarm_r',
    '右手捩': 'lowerarm_twist_01_r',
    '右手首': 'hand_r',
    '右親指０': 'thumb_01_r',
    '右親指１': 'thumb_02_r',
    '右親指２': 'thumb_03_r',
    '右人指１': 'index_01_r',
    '右人指２': 'index_02_r',
    '右人指３': 'index_03_r',
    '右中指１': 'middle_01_r',
    '右中指２': 'middle_02_r',
    '右中指３': 'middle_03_r',
    '右薬指１': 'ring_01_r',
    '右薬指２': 'ring_02_r',
    '右薬指３': 'ring_03_r',
    '右小指１': 'pinky_01_r',
    '右小指２': 'pinky_02_r',
    '右小指３': 'pinky_03_r',
    # Legs & feet (both regular and MMD D-bones)
    '左足': 'thigh_l',
    '左足D': 'thigh_d_l',
    '左ひざ': 'calf_l',
    '左ひざD': 'calf_d_l',
    '左足首': 'foot_l',
    '左足首D': 'foot_d_l',
    '左つま先': 'ball_l',
    '左足先EX': 'toe_ex_l',
    '右足': 'thigh_r',
    '右足D': 'thigh_d_r',
    '右ひざ': 'calf_r',
    '右ひざD': 'calf_d_r',
    '右足首': 'foot_r',
    '右足首D': 'foot_d_r',
    '右つま先': 'ball_r',
    '右足先EX': 'toe_ex_r',
}

# Common Japanese facial shape key names -> readable ASCII morph target names
MMD_TO_UE_MORPHS: dict[str, str] = {
    'まばたき': 'Blink',
    '笑い': 'Blink_Smile',
    'ウィンク': 'Wink_L',
    'ウィンク右': 'Wink_R',
    'ウィンク２': 'Wink2_L',
    'ｳｨﾝｸ２右': 'Wink2_R',
    'なごみ': 'Calm_Eyes',
    'じと目': 'Half_Eyes',
    'びっくり': 'Surprise_Eyes',
    'あ': 'Mouth_A',
    'い': 'Mouth_I',
    'う': 'Mouth_U',
    'え': 'Mouth_E',
    'お': 'Mouth_O',
    'にやり': 'Smile_Grin',
    'にっこり': 'Smile_Soft',
    '真面目': 'Brow_Serious',
    '困る': 'Brow_Sad',
    'にこり': 'Brow_Happy',
    '怒り': 'Brow_Angry',
    '上': 'Brow_Up',
    '下': 'Brow_Down',
}


def sanitize_ascii(name: str, prefix: str = 'item', max_len: int = 48) -> str:
    """Convert any Unicode string into a deterministic UE-safe ASCII identifier [A-Za-z0-9_]."""
    cleaned = re.sub(r'[^A-Za-z0-9_]+', '_', name).strip('_')
    cleaned = re.sub(r'_+', '_', cleaned)
    if not cleaned or cleaned[0].isdigit():
        h = hashlib.sha1(name.encode('utf-8')).hexdigest()[:8]
        cleaned = f'{prefix}_{cleaned}_{h}' if cleaned else f'{prefix}_{h}'
    if len(cleaned) > max_len:
        h = hashlib.sha1(name.encode('utf-8')).hexdigest()[:6]
        cleaned = f'{cleaned[:max_len - 7]}_{h}'
    return cleaned


def build_bone_name_map(bone_names: list[str], ascii_bones: bool = True) -> dict[str, str]:
    """Build bijective `{orig_bone_name: exported_bone_name}` map.

    Reserves `'root'` for the unified scene-origin root bone.
    """
    used = {'root'}
    mapping: dict[str, str] = {}
    for orig in bone_names:
        if not ascii_bones:
            cand = orig if orig.lower() != 'root' else 'orig_root'
        else:
            if orig in MMD_TO_UE_BONES:
                cand = MMD_TO_UE_BONES[orig]
            else:
                # Preserve pure ASCII bone names cleanly, otherwise hash-tag deterministically
                if orig.isascii():
                    cand = sanitize_ascii(orig, prefix='bone', max_len=52)
                else:
                    # Keep any ASCII suffix/numbers plus short deterministic hash
                    ascii_part = re.sub(r'[^A-Za-z0-9_]+', '_', orig).strip('_')
                    h = hashlib.sha1(orig.encode('utf-8')).hexdigest()[:8]
                    cand = f'bone_{ascii_part}_{h}' if ascii_part else f'bone_{h}'
                    cand = cand[:52]
                if cand.lower() == 'root':
                    cand = 'orig_root'
        base = cand
        suffix = 1
        while cand in used:
            cand = f'{base}_{suffix}'
            suffix += 1
        used.add(cand)
        mapping[orig] = cand
    return mapping


def build_unique_ascii_map(names: list[str], prefix: str, overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Map material/morph/texture names to unique UE-safe ASCII names."""
    used: set[str] = set()
    mapping: dict[str, str] = {}
    overrides = overrides or {}
    for orig in names:
        if orig in overrides:
            cand = overrides[orig]
        elif orig.isascii():
            cand = sanitize_ascii(orig, prefix=prefix, max_len=48)
        else:
            h = hashlib.sha1(orig.encode('utf-8')).hexdigest()[:6]
            ascii_part = re.sub(r'[^A-Za-z0-9_]+', '_', orig).strip('_')
            cand = f'{prefix}_{ascii_part}_{h}' if ascii_part else f'{prefix}_{h}'
            cand = cand[:48]
        base = cand
        k = 1
        while cand in used:
            cand = f'{base}_{k}'
            k += 1
        used.add(cand)
        mapping[orig] = cand
    return mapping
