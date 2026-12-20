"""Listening-fidelity metric: how much of the source's band energy a plan keeps.

Both the full source selection and a plan are synthesised at one gain and compared
in 1/3-octave-like bands over 100 ms frames. ``deficit_db`` is the frame-average
loudness the plan lacks (positive = quieter than the source) in frames where the
source band is audible; it is a proxy for "the bass / treble is missing", not a
substitute for listening.
"""
import numpy as np

from .audio import RATE, resolve_synth_notes, synthesize, synthesize_resolved

FRAME = 4096
HOP = 4410
EDGES = [40 * 2 ** (k / 3) for k in range(0, 22)]   # 40 Hz .. ~5 kHz
BANDS = (('bass <130Hz', 0, 130), ('low-mid 130-260', 130, 260), ('mid 260-520', 260, 520),
         ('high-mid 520-1k', 520, 1050), ('treble >1k', 1050, 6000))


def band_levels(audio):
    mono = audio.mean(axis=1)
    window = np.hanning(FRAME)
    if len(mono) <= FRAME:
        return np.zeros((0, len(EDGES) - 1), dtype=np.float64)
    # Exact match to range(0, len(mono) - FRAME, HOP) using zero-copy strided window view
    frames = np.lib.stride_tricks.sliding_window_view(mono, FRAME)[:len(mono) - FRAME:HOP] * window
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(FRAME, 1 / RATE)
    out = np.stack([spectrum[:, (freqs >= low) & (freqs < high)].sum(axis=1) for _, low, high in
                    ((None, a, b) for a, b in zip(EDGES, EDGES[1:]))], axis=1)
    return 10 * np.log10(out + 1e-12)


def compare(timeline, kept_ids, cut_releases, source_ids=None, reference=None):
    if reference is None:
        source_ids = source_ids or [n['id'] for n in timeline['notes']]
        src_rows, dur = resolve_synth_notes(timeline, source_ids)
        plan_rows, _ = resolve_synth_notes(timeline, kept_ids, duration=dur, cut_releases=cut_releases)
        # Synthesize notes shared identically between source and plan ONCE, then add only diff notes!
        src_by_id = {r[0]: r for r in src_rows}
        common = []
        plan_only = []
        matched_ids = set()
        for r in plan_rows:
            sr = src_by_id.get(r[0])
            if sr is not None and abs(sr[3] - r[3]) < 1e-9 and sr[1] == r[1] and abs(sr[2] - r[2]) < 1e-9 and sr[4] == r[4]:
                common.append(r)
                matched_ids.add(r[0])
            else:
                plan_only.append(r)
        src_only = [r for r in src_rows if r[0] not in matched_ids]
        common_audio = synthesize_resolved(common, dur)
        if not src_only and not plan_only:
            reference = band_levels(common_audio)
            plan = reference
        else:
            src_audio = synthesize_resolved(src_only, dur, out=common_audio.copy()) if src_only else common_audio
            plan_audio = synthesize_resolved(plan_only, dur, out=common_audio.copy()) if plan_only else common_audio
            reference = band_levels(src_audio)
            plan = band_levels(plan_audio)
    else:
        plan = band_levels(synthesize(timeline, kept_ids, cut_releases=cut_releases)[0])
    frames = min(len(reference), len(plan))
    if frames == 0:
        report = {name: 0.0 for name, _, _ in BANDS}
        report['overall'] = 0.0
        return report, reference[:0]
    reference, plan = reference[:frames], plan[:frames]
    floor = reference.max() - 60
    centres = np.array([np.sqrt(a * b) for a, b in zip(EDGES, EDGES[1:])])
    report = {}
    for name, low, high in BANDS:
        cols = (centres >= low) & (centres < high)
        audible = reference[:, cols] > floor
        deficit = np.where(audible, np.maximum(reference[:, cols] - plan[:, cols], 0.), 0.)
        report[name] = round(float(deficit.sum() / max(audible.sum(), 1)), 3)
    report['overall'] = round(float(np.mean(list(report.values()))), 3)
    return report, reference
