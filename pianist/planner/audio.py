"""Listening preview of a note selection.

``render`` (the preview.wav of a run) plays the selected notes with the source CC64 on a sampled grand piano
(FluidSynth with Dore Mark's Fazioli F308 SF2; see TOOLS_DIR) and writes WAV with one uniform gain (peak to
PEAK_DB), nothing else: no compression, EQ or effects (FluidSynth's reverb and chorus off). A note the planner shortens is let go at its key
lift, so its sound stops where the source damper closes after it.

``synthesize`` is the plainer in-house sampler (a General MIDI DLS bank, the envelope of lib/render_bound_piano_audio.py)
the fidelity measure compares plans with: unnormalised, at one gain for two plans. Uses the platform's built-in
GM DLS bank (Windows ``gm.dls`` or macOS ``gs_instruments.dls``).
"""
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

_njit = None
try:
    from numba import njit as _njit
except ImportError:
    _njit = None

_REGIONS_CACHE = {}

from midi_input.damper_open_tail import DamperClock
from midi_input.preview_clock import selected_preview_clock
from performer.nb_pool import dispatch_chunks

TOOLS = Path(__file__).resolve().parents[1] / 'lib'
RATE = 44100
TOOLS_DIR = Path(__file__).resolve().parents[2] / 'tools'     # downloaded once, never committed (README)
_DEFAULT_FS = TOOLS_DIR / 'fluidsynth' / 'bin' / ('fluidsynth.exe' if sys.platform == 'win32' else 'fluidsynth')
if not _DEFAULT_FS.is_file() and shutil.which('fluidsynth'):
    _DEFAULT_FS = Path(shutil.which('fluidsynth'))
FLUIDSYNTH = Path(os.environ.get('PIANOMOTION_FLUIDSYNTH') or _DEFAULT_FS)
SOUNDFONT = Path(os.environ.get('PIANOMOTION_SOUNDFONT', TOOLS_DIR / 'fazioli' / "Dore Mark's Fazioli F308-v2.6.sf2"))
SYNTH_GAIN = .5                       # FluidSynth's master gain: its 16-bit output clips at 1.0 with this piano; halved
                                      # again if a render still reaches full scale (the WAV's gain is set after)
PEAK_DB = -1.
MIDI_TICKS_PER_SECOND = 2000          # the preview MIDI's clock (0.5 ms)


def soundbank():
    """The platform's built-in GM DLS bank ``synthesize`` reads (Windows ``gm.dls`` or macOS ``gs_instruments.dls``)."""
    candidates = []
    if os.environ.get('PIANOMOTION_DLS'):
        candidates.append(Path(os.environ['PIANOMOTION_DLS']))
    if sys.platform == 'win32':
        candidates.append(Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'drivers' / 'gm.dls')
    elif sys.platform == 'darwin':
        candidates.append(Path('/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls'))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        'no built-in General MIDI DLS bank found for the fidelity preview '
        '(Windows: %SystemRoot%\\System32\\drivers\\gm.dls, macOS: gs_instruments.dls, or set PIANOMOTION_DLS)')


def _regions():
    sb = str(soundbank())
    hit = _REGIONS_CACHE.get(sb)
    if hit is not None:
        return hit
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    from render_bound_piano_audio import piano_regions
    regs = piano_regions(Path(sb))
    # Pack flat float64 PCM table once for O(1) compiled multi-threaded synthesis
    offsets = np.zeros(len(regs), dtype=np.int64)
    lengths = np.zeros(len(regs), dtype=np.int64)
    loop_starts = np.zeros(len(regs), dtype=np.float64)
    loop_lens = np.zeros(len(regs), dtype=np.float64)
    rates = np.zeros(len(regs), dtype=np.float64)
    unities = np.zeros(len(regs), dtype=np.float64)
    cents = np.zeros(len(regs), dtype=np.float64)
    lows = np.zeros(len(regs), dtype=np.int64)
    highs = np.zeros(len(regs), dtype=np.int64)
    pcm_parts = []
    cur = 0
    for i, r in enumerate(regs):
        snd = np.ascontiguousarray(r['sound'], dtype=np.float64)
        offsets[i] = cur
        lengths[i] = len(snd)
        loop_starts[i] = float(r['loop_start'])
        loop_lens[i] = float(r['loop_length'])
        rates[i] = float(r['rate'])
        unities[i] = float(r['unity'])
        cents[i] = float(r['cents'])
        lows[i] = int(r['low'])
        highs[i] = int(r['high'])
        pcm_parts.append(snd)
        cur += len(snd)
    pcm_all = np.concatenate(pcm_parts) if pcm_parts else np.zeros(1, dtype=np.float64)
    pitch_to_reg = np.zeros(128, dtype=np.int64)
    for p in range(128):
        ri = 0
        for i in range(len(regs)):
            if lows[i] <= p <= highs[i]:
                ri = i
                break
        pitch_to_reg[p] = ri
    packed = dict(
        regions=regs, pcm=pcm_all, offsets=offsets, lengths=lengths,
        loop_starts=loop_starts, loop_lens=loop_lens, rates=rates,
        unities=unities, cents=cents, pitch_to_reg=pitch_to_reg,
    )
    _REGIONS_CACHE[sb] = packed
    return packed


if _njit is not None:

    @_njit(cache=True, nogil=True)
    def _synth_chunk_nb(
        s0, s1,
        starts, counts, reg_ids, step_pos, holds, decays, gain_L, gain_R,
        pcm, offsets, lengths, loop_starts, loop_lens,
        inv_rate, audio,
    ):
        n_notes = starts.shape[0]
        inv_rel = 1.0 / 0.16
        for ni in range(n_notes):
            st = starts[ni]
            cnt = counts[ni]
            en = st + cnt
            if en <= s0 or st >= s1:
                continue
            k0 = s0 - st
            if k0 < 0:
                k0 = 0
            k1 = s1 - st
            if k1 > cnt:
                k1 = cnt
            if k0 >= k1:
                continue

            ri = reg_ids[ni]
            off = offsets[ri]
            rlen = lengths[ri]
            rlen_m1 = rlen - 1
            lstart = loop_starts[ri]
            llen = loop_lens[ri]
            has_loop = llen > 0.0

            sp = step_pos[ni]
            hld = holds[ni]
            dec = decays[ni]
            inv_dec = 1.0 / dec
            r_dec = math.exp(-inv_rate * inv_dec)
            r_rel = math.exp(-inv_rate * inv_rel)
            gL = gain_L[ni]
            gR = gain_R[ni]

            t0 = k0 * inv_rate
            e_dec = math.exp(-t0 * inv_dec)
            in_rel = t0 > hld
            e_rel = math.exp(-(t0 - hld) * inv_rel) if in_rel else 1.0

            for k in range(k0, k1):
                t = k * inv_rate
                if k > k0:
                    if (k & 2047) == 0:
                        e_dec = math.exp(-t * inv_dec)
                    else:
                        e_dec *= r_dec
                    if in_rel:
                        if (k & 2047) == 0:
                            e_rel = math.exp(-(t - hld) * inv_rel)
                        else:
                            e_rel *= r_rel
                    elif t > hld:
                        in_rel = True
                        e_rel = math.exp(-(t - hld) * inv_rel)
                att = (t * 250.0) if t < 0.004 else 1.0
                pos = t * sp
                if has_loop:
                    if pos >= lstart:
                        pos = lstart + ((pos - lstart) % llen)
                else:
                    if pos > rlen_m1:
                        pos = float(rlen_m1)
                idx = int(pos)
                if idx >= rlen_m1:
                    s_val = pcm[off + rlen_m1]
                else:
                    frac = pos - idx
                    s0_v = pcm[off + idx]
                    s_val = s0_v + frac * (pcm[off + idx + 1] - s0_v)
                v = s_val * e_dec * att * e_rel
                out_i = st + k
                audio[out_i, 0] += v * gL
                audio[out_i, 1] += v * gR


def resolve_synth_notes(timeline, note_ids, duration=None, cut_releases=None):
    """Resolve effective `(id, pitch, start_s, hold_s, velocity)` rows for `synthesize` / `fidelity.compare`."""
    cut_releases = cut_releases or {}
    duration = duration or float(timeline['duration']) + 1.
    wanted = set(note_ids)
    plan = dict(musical_damper_policy='final_open_source_interval', source_note_inventory=timeline['notes'],
                notes=[dict(n, physical_release=n['end']) for n in timeline['notes'] if n['id'] in wanted])
    rows = selected_preview_clock(timeline, plan, duration)
    damper = DamperClock(timeline) if cut_releases else None
    channel = {n['id']: n['channel'] for n in timeline['notes']} if cut_releases else None
    resolved = []
    for note in rows:
        hold = float(note['hold_seconds'])
        nid = note['id']
        if cut_releases and nid in cut_releases:
            closure = damper.damping_time(channel[nid], cut_releases[nid])
            if closure is not None:
                hold = min(hold, float(closure) - float(note['start']))
        resolved.append((nid, int(note['pitch']), float(note['start']), hold, float(note['velocity'])))
    return resolved, duration


def synthesize_resolved(resolved, duration, out=None):
    """Mix resolved `(id, pitch, start_s, hold_s, velocity)` notes into stereo float64 PCM."""
    n_samples = math.ceil(duration * RATE)
    audio = np.zeros((n_samples, 2), dtype=np.float64) if out is None else out
    if not resolved:
        return audio
    reg_pack = _regions()
    m = len(resolved)
    if _njit is not None:
        starts = np.empty(m, dtype=np.int64)
        counts = np.empty(m, dtype=np.int64)
        reg_ids = np.empty(m, dtype=np.int64)
        step_pos = np.empty(m, dtype=np.float64)
        holds = np.empty(m, dtype=np.float64)
        decays = np.empty(m, dtype=np.float64)
        gain_L = np.empty(m, dtype=np.float64)
        gain_R = np.empty(m, dtype=np.float64)
        p2r = reg_pack['pitch_to_reg']
        rates = reg_pack['rates']
        unities = reg_pack['unities']
        cents = reg_pack['cents']
        for i, (_, pitch, start_s, hold_s, vel) in enumerate(resolved):
            length = min(duration - start_s, hold_s + 0.65)
            n_len = math.ceil(length * RATE) if length > 0.0 else 0
            st = round(start_s * RATE)
            cnt = min(n_len, n_samples - st) if st < n_samples else 0
            if cnt < 0:
                cnt = 0
            ri = p2r[pitch]
            ratio = 2.0 ** ((pitch - unities[ri] - cents[ri] / 100.0) / 12.0)
            vel_g = (vel / 127.0) ** 1.6
            pan = min(max((pitch - 60.0) / 42.0, -0.65), 0.65)
            starts[i] = st
            counts[i] = cnt
            reg_ids[i] = ri
            step_pos[i] = rates[ri] * ratio
            holds[i] = hold_s
            decays[i] = 2.8 - 1.4 * min(max((pitch - 36.0) / 60.0, 0.0), 1.0)
            gain_L[i] = vel_g * math.sqrt((1.0 - pan) * 0.5)
            gain_R[i] = vel_g * math.sqrt((1.0 + pan) * 0.5)

        args_tail = (
            starts, counts, reg_ids, step_pos, holds, decays, gain_L, gain_R,
            reg_pack['pcm'], reg_pack['offsets'], reg_pack['lengths'],
            reg_pack['loop_starts'], reg_pack['loop_lens'],
            1.0 / RATE, audio,
        )
        if m < 16:
            _synth_chunk_nb(0, n_samples, *args_tail)
        else:
            dispatch_chunks(_synth_chunk_nb, n_samples, *args_tail, min_per_chunk=32768)
        return audio

    regs = reg_pack['regions']
    for _, pitch, start_s, hold, vel in resolved:
        length = min(duration - start_s, hold + .65)
        if length <= 0.:
            continue
        region = next(r for r in regs if r['low'] <= pitch <= r['high'])
        t = np.arange(math.ceil(length * RATE)) / RATE
        ratio = 2 ** ((pitch - region['unity'] - region['cents'] / 100) / 12)
        positions = t * region['rate'] * ratio
        if region['loop_length']:
            begin = region['loop_start']
            positions = np.where(positions >= begin, begin + np.mod(positions - begin, region['loop_length']), positions)
        else:
            positions = np.minimum(positions, len(region['sound']) - 1)
        sound = np.interp(positions, np.arange(len(region['sound'])), region['sound'])
        decay = 2.8 - 1.4 * np.clip((pitch - 36) / 60, 0, 1)
        envelope = np.exp(-t / decay) * np.minimum(1, t / .004) * np.exp(-np.maximum(0, t - hold) / .16)
        sound *= envelope * (vel / 127) ** 1.6
        pan = np.clip((pitch - 60) / 42, -.65, .65)
        gains = np.array([math.sqrt((1 - pan) / 2), math.sqrt((1 + pan) / 2)])
        start = round(start_s * RATE)
        count = min(len(sound), len(audio) - start)
        if count > 0:
            audio[start:start + count] += sound[:count, None] * gains
    return audio


def render(timeline, note_ids, path, duration=None, cut_releases=None, lead=0., start_s=0.0, end_s=None):
    """Write the preview WAV of ``note_ids`` (``cut_releases``: {note id: key lift} for notes the plan shortens);
    returns the number of sounding notes. ``duration`` pads or trims the file to that many seconds; ``lead``:
    seconds of silence before the piece (the hands' silent lead-in).
    Optional ``start_s`` / ``end_s`` slices FluidSynth cleanly with 4s pre-roll + initial CC64 state so a
    12s mid-piece debug clip synthesizes in <0.6s while preserving sustained bass & pedal decay across ``start_s``!"""
    cut_releases = cut_releases or {}
    wanted = set(note_ids)
    start_s = max(0.0, float(start_s or 0.0))
    pre_t0 = max(0.0, start_s - 4.0) if start_s > 1e-6 else 0.0
    t_max = float(end_s) + 0.6 if end_s is not None else None
    events = []
    n_rendered = 0
    for n in timeline['notes']:
        if n['id'] not in wanted:
            continue
        ns = float(n['start'])
        ne = float(cut_releases[n['id']]) if (n['id'] in cut_releases and cut_releases[n['id']] < n['end']) else float(n['end'])
        if ne < pre_t0 - 1e-6:
            continue
        if t_max is not None and ns > t_max:
            continue
        if ns < pre_t0:
            # Note started before pre_t0 but still sounds past pre_t0: strike quietly at pre_t0 to seed sustain
            s_emit = 0.0
        else:
            s_emit = ns - pre_t0
        e_emit = max(s_emit + 0.01, ne - pre_t0)
        if t_max is not None:
            e_emit = min(e_emit, (t_max - pre_t0) + 0.2)
        n_rendered += 1
        events.append((s_emit, 1, bytes([0x90 | n['channel'], n['pitch'], max(1, n['velocity'])])))
        rel_ord = 3 if (n['id'] in cut_releases and cut_releases[n['id']] < n['end']) else 0
        events.append((e_emit, rel_ord, bytes([0x80 | n['channel'], n['pitch'], 0])))

    # Track CC64 damper state up to pre_t0 so mid-piece slices inherit active sustain pedal cleanly
    cc64_at_pre = {}
    for e in timeline['events']:
        m = e['message']
        if m['type'] == 'control_change':
            sec = float(e['seconds'])
            if sec <= pre_t0 + 1e-9:
                if m['control'] == 64:
                    cc64_at_pre[m['channel']] = m['value']
                continue
            if t_max is not None and sec > t_max:
                continue
            order = 0 if m['control'] == 64 and m['value'] < 64 else 2
            events.append((sec - pre_t0, order, bytes([0xB0 | m['channel'], m['control'], m['value']])))
    for ch, val in cc64_at_pre.items():
        if val >= 64:
            events.append((0.0, 0, bytes([0xB0 | ch, 64, val])))
    events.sort(key=lambda e: (round(e[0] * MIDI_TICKS_PER_SECOND), e[1]))   # by MIDI tick: an instant is one tick
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        midi, raw = Path(folder) / 'preview.mid', Path(folder) / 'preview.wav'
        midi.write_bytes(_midi_file(events))
        gain = SYNTH_GAIN
        while True:
            subprocess.run([str(FLUIDSYNTH), '-ni', '-q', '-R', '0', '-C', '0', '-g', str(gain), '-r', str(RATE), '-F', str(raw),
                            str(SOUNDFONT), str(midi)], check=True, capture_output=True)
            with wave.open(str(raw), 'rb') as reader:
                channels, width = reader.getnchannels(), reader.getsampwidth()
                samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype='<i2').reshape(-1, channels)
            if samples.size == 0 or np.abs(samples.astype(np.int32)).max() < 32767 or gain < .01:
                break
            gain /= 2
        audio = samples / 32768.
    # Trim off pre-roll before start_s so frame 0 aligns exactly with start_s
    if start_s > pre_t0 + 1e-6:
        drop_n = round((start_s - pre_t0) * RATE)
        audio = audio[drop_n:] if drop_n < len(audio) else np.zeros((1, channels))
    if end_s is not None and duration is None:
        duration = max(0.05, float(end_s) - start_s)
    if duration is not None:
        frames = math.ceil(duration * RATE)
        audio = np.pad(audio, ((0, max(0, frames - len(audio))), (0, 0)))[:frames]
    if lead > 1e-6:
        audio = np.pad(audio, ((round(lead * RATE), 0), (0, 0)))
    audio = audio * (10 ** (PEAK_DB / 20) / max(float(np.abs(audio).max()), 1e-8))
    with wave.open(str(path), 'wb') as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(RATE)
        writer.writeframes(np.round(audio * 32767).astype('<i2').tobytes())
    return n_rendered


def _midi_file(events):
    """Type-0 standard MIDI file of (seconds, order, message bytes), at 120 bpm (MIDI_TICKS_PER_SECOND)."""
    def number(value):
        out = [value & 0x7F]
        value >>= 7
        while value:
            out.append(0x80 | value & 0x7F)
            value >>= 7
        return bytes(reversed(out))
    track = bytearray(number(0) + b'\xff\x51\x03' + (500000).to_bytes(3, 'big'))
    last = 0
    for seconds, _, message in events:
        tick = max(0, round(seconds * MIDI_TICKS_PER_SECOND))
        track += number(tick - last) + message
        last = tick
    track += number(0) + b'\xff\x2f\x00'
    return (b'MThd' + struct.pack('>IHHH', 6, 0, 1, MIDI_TICKS_PER_SECOND // 2)
            + b'MTrk' + struct.pack('>I', len(track)) + track)


def synthesize(timeline, note_ids, duration=None, cut_releases=None):
    """Unnormalised stereo signal (so two plans can be compared at one gain) and its note count.

    ``cut_releases``: {note id: key lift} for notes whose sound the plan shortens.
    """
    resolved, dur = resolve_synth_notes(timeline, note_ids, duration=duration, cut_releases=cut_releases)
    audio = synthesize_resolved(resolved, dur)
    return audio, len(resolved)
