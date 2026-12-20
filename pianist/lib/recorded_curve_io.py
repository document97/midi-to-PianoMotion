"""Write recorded LINEAR knots without Blender's proximity deduplication.

FCurve.update() merges knots within its frame threshold. A physical release
event may be closer to a regular solve sample, and neither may be discarded.
Keep editable linear keys, check float32 storage, and reject silent loss.
"""
import numpy as np


_LIN_ENUM_VAL = None


def _linear_enum_value():
    global _LIN_ENUM_VAL
    if _LIN_ENUM_VAL is None:
        import bpy
        _LIN_ENUM_VAL = int(bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value)
    return _LIN_ENUM_VAL


def replace_linear_curve(curve, frames, values):
    frames = np.asarray(frames, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if frames.ndim != 1 or values.shape != frames.shape or not len(frames):
        raise ValueError('Recorded curve requires matching nonempty scalar arrays')
    if not np.all(np.isfinite(frames)) or not np.all(np.isfinite(values)):
        raise ValueError('Recorded curve contains nonfinite knots')
    stored = np.column_stack((frames, values)).astype(np.float32)
    if not np.all(np.diff(frames) > 0) or not np.all(np.diff(stored[:, 0]) > 0):
        raise ValueError('Recorded times must remain distinct in Blender float32 frames')
    if len(curve.sampled_points) or len(curve.modifiers):
        raise ValueError('Recorded linear writer does not replace sampled or modified curves')
    points = curve.keyframe_points
    if len(points):
        if hasattr(points, 'clear'):
            points.clear()
        else:
            for index in range(len(points) - 1, -1, -1):
                points.remove(points[index], fast=True)
    points.add(len(frames))
    points.foreach_set('co', stored.ravel())
    try:
        lin_val = _linear_enum_value()
        points.foreach_set('interpolation', np.full(len(frames), lin_val, dtype=np.int32))
    except Exception:
        for point in points:
            point.interpolation = 'LINEAR'
    # Knots are strictly sorted (verified above) and LINEAR interpolation uses no Bezier handles;
    # avoid FCurve.update() (which silently deduplicates close knots) and redundant sort/handles_recalc.
    curve.id_data.update_tag()
    observed = np.empty((len(points), 2), dtype=np.float32)
    points.foreach_get('co', observed.ravel())
    if not np.array_equal(observed, stored):
        raise ValueError('Blender changed recorded knot count, clock or value')

