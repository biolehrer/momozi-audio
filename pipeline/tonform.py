"""Tonverlauf eines Einsilbers an den Verlauf einer echten Sprecherin angleichen (PSOLA über Praat/parselmouth).

Vorlage: Median-Tonverläufe von Yue Tan (Shtooka), je Ton 10 Punkte in Halbtönen relativ zu ihrer mittleren Tonhöhe,
gemessen an ~60 Einsilbern je Ton (ton.py). Für die KI-Stimme relativ zu deren mittlerer Einsilber-Tonhöhe angewendet.
alpha mischt zwischen eigenem Verlauf der Stimme (0) und Vorlage (1). Nur der stimmhafte Silbenkern wird geformt.
"""
import numpy as np, parselmouth
from parselmouth.praat import call

TEMPLATE = {
    1: [4.9, 4.9, 4.8, 4.7, 4.6, 4.6, 4.5, 4.5, 4.4, 4.4],
    2: [-1.2, -1.7, -2.3, -2.4, -2.3, -1.9, -1.3, 0.0, 1.4, 2.7],
    3: [-0.6, -1.8, -2.9, -3.8, -4.4, -4.5, -4.4, -4.0, -3.1, -1.2],
    4: [7.4, 7.3, 7.2, 6.6, 6.0, 5.2, 4.2, 2.6, 1.1, 0.0],
}

import os
F0 = tuple(map(float, os.environ.get('TON_F0', '110,520').split(',')))  # Tonhöhenbereich der Stimme; zm_013: TON_F0=60,300

def core_interval(snd, fmin=None, fmax=None):
    fmin, fmax = fmin or F0[0], fmax or F0[1]
    p = snd.to_pitch_ac(time_step=0.005, pitch_floor=fmin, pitch_ceiling=fmax)
    f = p.selected_array['frequency']; t = p.xs()
    inten = snd.to_intensity(minimum_pitch=fmin).values[0]; ti = snd.to_intensity(minimum_pitch=fmin).xs()
    loud = np.interp(t, ti, inten) > inten.max() - 15
    ok = (f > 0) & loud
    idx = np.where(ok)[0]
    if len(idx) < 8:
        return None
    runs = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
    r = max(runs, key=len)
    return t[r[0]], t[r[-1]], t[r], f[r]

# mittlere Dauer des stimmhaften Silbenkerns bei Yue Tan (s), je Ton
CORE_DUR = {1: 0.28, 2: 0.36, 3: 0.38, 4: 0.20}


def reshape(y, sr, tone, ref_hz, alpha=1.0, dur=0.0, max_stretch=2.0):
    """dur: 0 = Dauer lassen, 1 = Silbenkern auf die Dauer der echten Sprecherin dehnen (höchstens max_stretch)."""
    if tone not in TEMPLATE:
        return y
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    c = core_interval(snd)
    if c is None:
        return y
    t0, t1, tt, ff = c
    man = call(snd, 'To Manipulation', 0.005, 75, 600)
    tier = call('Create PitchTier', 'neu', snd.xmin, snd.xmax)
    xs = np.linspace(t0, t1, 10)
    own = 12 * np.log2(np.interp(xs, tt, ff) / ref_hz)
    tgt = (1 - alpha) * own + alpha * np.array(TEMPLATE[tone])
    for x, s in zip(xs, tgt):
        call(tier, 'Add point', float(x), float(ref_hz * 2 ** (s / 12)))
    call([tier, man], 'Replace pitch tier')
    if dur > 0:
        f = min(max_stretch, max(1.0, 1 + dur * (CORE_DUR[tone] / max(t1 - t0, 0.05) - 1)))
        dt = call('Create DurationTier', 'd', snd.xmin, snd.xmax)
        ramp = 0.02
        call(dt, 'Add point', max(snd.xmin, t0 - ramp), 1.0); call(dt, 'Add point', t0, f)
        call(dt, 'Add point', t1, f); call(dt, 'Add point', min(snd.xmax, t1 + ramp), 1.0)
        call([dt, man], 'Replace duration tier')
    out = call(man, 'Get resynthesis (overlap-add)')
    return out.values[0].astype(np.float32)
