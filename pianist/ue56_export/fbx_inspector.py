"""Pure-Python binary FBX 7.4+ header & metadata inspector (zero external dependencies).

Used for offline verification of UE 5.6 FBX exports without needing Unreal Engine installed:
checks GlobalSettings (UnitScaleFactor, UpAxis, FrontAxis, CoordAxis, CustomFrameRate),
Model nodes & Lcl Scaling, LimbNode bone count / leaf-bone absence, BlendShape count, and
AnimationStack / AnimationCurveNode presence.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any


_MAGIC = b'Kaydara FBX Binary  \x00'


def _read_prop(buf: bytes, pos: int) -> tuple[Any, int]:
    tc = chr(buf[pos])
    pos += 1
    if tc == 'Y':
        return struct.unpack_from('<h', buf, pos)[0], pos + 2
    if tc == 'C':
        return bool(buf[pos]), pos + 1
    if tc == 'I':
        return struct.unpack_from('<i', buf, pos)[0], pos + 4
    if tc == 'F':
        return struct.unpack_from('<f', buf, pos)[0], pos + 4
    if tc == 'D':
        return struct.unpack_from('<d', buf, pos)[0], pos + 8
    if tc == 'L':
        return struct.unpack_from('<q', buf, pos)[0], pos + 8
    if tc in ('S', 'R'):
        n = struct.unpack_from('<I', buf, pos)[0]
        pos += 4
        raw = buf[pos:pos + n]
        return (raw.decode('utf-8', errors='replace') if tc == 'S' else raw), pos + n
    if tc in ('f', 'd', 'l', 'i', 'b'):
        arr_len, encoding, comp_len = struct.unpack_from('<III', buf, pos)
        pos += 12
        # Skip raw payload for speed (metadata inspection doesn't need multi-MB mesh buffers)
        return (f'<{tc}[{arr_len}]>', pos + comp_len)
    raise ValueError(f'Unknown FBX property type {tc!r} at offset {pos - 1}')


def _read_node(buf: bytes, pos: int, is_64: bool) -> tuple[dict | None, int]:
    if is_64:
        end_off, num_props, prop_list_len = struct.unpack_from('<QQQ', buf, pos)
        pos += 24
    else:
        end_off, num_props, prop_list_len = struct.unpack_from('<III', buf, pos)
        pos += 12
    name_len = buf[pos]
    pos += 1
    if end_off == 0 and num_props == 0 and prop_list_len == 0 and name_len == 0:
        return None, pos
    name = buf[pos:pos + name_len].decode('utf-8', errors='replace')
    pos += name_len
    props = []
    for _ in range(num_props):
        val, pos = _read_prop(buf, pos)
        props.append(val)
    children = []
    sentinel_size = 25 if is_64 else 13
    while pos < end_off:
        if end_off - pos == sentinel_size and buf[pos:end_off] == b'\x00' * sentinel_size:
            pos = end_off
            break
        child, pos = _read_node(buf, pos, is_64)
        if child is None:
            break
        children.append(child)
    return {'name': name, 'props': props, 'children': children}, end_off


def inspect_fbx(path: str | Path) -> dict[str, Any]:
    """Parse a binary FBX file and return structured UE-readiness metadata."""
    data = Path(path).read_bytes()
    if not data.startswith(_MAGIC):
        raise ValueError(f'{path} is not a binary FBX file')
    version = struct.unpack_from('<I', data, 23)[0]
    is_64 = version >= 7500
    pos = 27
    top_nodes = []
    while pos < len(data) - (25 if is_64 else 13):
        node, pos = _read_node(data, pos, is_64)
        if node is None:
            break
        top_nodes.append(node)

    global_settings: dict[str, Any] = {}
    models: list[dict[str, Any]] = []
    bones: list[str] = []
    leaf_bones: list[str] = []
    blendshapes: list[str] = []
    anim_stacks: list[str] = []
    anim_curve_nodes = 0
    materials: list[str] = []
    textures: list[str] = []

    for node in top_nodes:
        nm = node['name']
        if nm == 'GlobalSettings':
            for ch in node['children']:
                if ch['name'] == 'Properties70':
                    for p in ch['children']:
                        if p['name'] == 'P' and len(p['props']) >= 5:
                            pname = p['props'][0]
                            global_settings[pname] = p['props'][4] if len(p['props']) == 5 else p['props'][4:]
        elif nm == 'Objects':
            for obj in node['children']:
                onm = obj['name']
                props = obj['props']
                if onm == 'Model' and len(props) >= 3:
                    raw_name = str(props[1]).split('\x00')[0]
                    mtype = str(props[2])
                    lcl_scale = (1.0, 1.0, 1.0)
                    lcl_trans = (0.0, 0.0, 0.0)
                    for ch in obj['children']:
                        if ch['name'] == 'Properties70':
                            for p in ch['children']:
                                if p['name'] == 'P' and len(p['props']) >= 7:
                                    if p['props'][0] == 'Lcl Scaling':
                                        lcl_scale = (float(p['props'][4]), float(p['props'][5]), float(p['props'][6]))
                                    elif p['props'][0] == 'Lcl Translation':
                                        lcl_trans = (float(p['props'][4]), float(p['props'][5]), float(p['props'][6]))
                    models.append({'name': raw_name, 'type': mtype, 'lcl_scale': lcl_scale, 'lcl_trans': lcl_trans})
                    if mtype == 'LimbNode':
                        bones.append(raw_name)
                        if raw_name.endswith('_end'):
                            leaf_bones.append(raw_name)
                elif onm == 'Deformer' and len(props) >= 3:
                    raw_name = str(props[1]).split('\x00')[0]
                    dtype = str(props[2])
                    if dtype == 'BlendShapeChannel':
                        blendshapes.append(raw_name)
                elif onm == 'AnimationStack' and len(props) >= 2:
                    anim_stacks.append(str(props[1]).split('\x00')[0])
                elif onm == 'AnimationCurveNode':
                    anim_curve_nodes += 1
                elif onm == 'Material' and len(props) >= 2:
                    materials.append(str(props[1]).split('\x00')[0])
                elif onm == 'Texture' and len(props) >= 2:
                    textures.append(str(props[1]).split('\x00')[0])

    non_ascii_bones = [b for b in bones if not b.isascii()]
    scaled_non_bones = [
        m for m in models
        if m['type'] != 'LimbNode' and any(abs(s - 1.0) > 1e-3 for s in m['lcl_scale'])
    ]

    return {
        'file': str(path),
        'fbx_version': version,
        'global_settings': {
            'UnitScaleFactor': global_settings.get('UnitScaleFactor'),
            'OriginalUnitScaleFactor': global_settings.get('OriginalUnitScaleFactor'),
            'UpAxis': global_settings.get('UpAxis'),
            'UpAxisSign': global_settings.get('UpAxisSign'),
            'FrontAxis': global_settings.get('FrontAxis'),
            'FrontAxisSign': global_settings.get('FrontAxisSign'),
            'CoordAxis': global_settings.get('CoordAxis'),
            'CoordAxisSign': global_settings.get('CoordAxisSign'),
            'CustomFrameRate': global_settings.get('CustomFrameRate'),
            'TimeMode': global_settings.get('TimeMode'),
        },
        'model_count': len(models),
        'bone_count': len(bones),
        'bones_sample': bones[:12],
        'has_root_bone': any(b == 'root' or b == 'piano_root' for b in bones),
        'leaf_bones_count': len(leaf_bones),
        'non_ascii_bones_count': len(non_ascii_bones),
        'scaled_non_bone_models': scaled_non_bones[:10],
        'blendshape_count': len(blendshapes),
        'blendshapes_sample': blendshapes[:10],
        'anim_stacks': anim_stacks,
        'anim_curve_nodes': anim_curve_nodes,
        'material_count': len(materials),
        'texture_count': len(textures),
    }


if __name__ == '__main__':
    import json
    import sys
    for arg in sys.argv[1:]:
        print(json.dumps(inspect_fbx(arg), indent=2, ensure_ascii=False))
