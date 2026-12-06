"""Nachbearbeitung im Roh-Audio (vor tidy/MP3): Stille am Ende kürzen, Pausen an Satzzeichen, Brummen am Anlaut."""
import numpy as np
import hum
from lib import K, SR

DELAY = 1105  # Samples Verzögerung durch Kodierer + Dekodierer (MP3 ohne LAME-Kopf), Bericht 7.3
PAUSE = {',': 0.18, ';': 0.18, ':': 0.18, '.': 0.35, '?': 0.35, '!': 0.35}
TAIL_DB = -45
TAIL_KEEP = 0.06


def frame_db(x, n=240):
    m = len(x) // n
    if m == 0:
        return np.array([-99.0])
    e = np.sqrt(np.mean(x[: m * n].astype(np.float64).reshape(m, n) ** 2, axis=1)) + 1e-9
    return 20 * np.log10(e / e.max())


def audible_end(x):
    """letztes Ende eines 10-ms-Rahmens über TAIL_DB zur lautesten Stelle (Samples)"""
    db = frame_db(x)
    idx = np.where(db > TAIL_DB)[0]
    return int((idx[-1] + 1) * 240) if len(idx) else len(x)


def trim_tail(seg):
    """Stille am Ende kürzen: hörbares Ende + 60 ms, dann blendet tidy 40 ms aus und setzt 100 ms Stille an"""
    e = min(len(seg), audible_end(seg) + int(TAIL_KEEP * SR))
    return seg[:e].copy()


def pause_inserts(r, a0, audio=None):
    """Stellen für zusätzliche Stille an Satzzeichen innerhalb der Zeile -> [(Sample in full, Anzahl)], Info"""
    audio = r['audio'] if audio is None else audio
    ps, step, o = r['ps'], r['step'], len(r['pre'])
    spans = r['spans']
    peak = np.sqrt(np.max(np.convolve(audio.astype(np.float64) ** 2, np.ones(240) / 240, mode='valid')))
    out, info = [], []
    for wi in range(len(spans) - 1):
        gap = ps[spans[wi][1]: spans[wi + 1][0]]
        marks = [c for c in gap if c in PAUSE]
        if not marks:
            continue
        target = max(PAUSE[c] for c in marks)
        x0, x1 = step(o + spans[wi][1]), step(o + spans[wi + 1][0])
        x0, x1 = max(a0, x0), max(a0 + 1, x1)
        if x1 - x0 < 240:
            x1 = x0 + 240
        w = audio[x0:x1].astype(np.float64)
        # leisester 10-ms-Abschnitt in der Lücke
        e = np.convolve(w ** 2, np.ones(240) / 240, mode='valid')
        m = int(np.argmin(e)) + 120 if len(e) else (x1 - x0) // 2
        pos = x0 + m
        # vorhandene Stille um diese Stelle (5-ms-Schritte unter −40 dB zur Spitze)
        thr = peak * 10 ** (-40 / 20)
        def quiet(i):
            s = audio[max(0, i - 60): i + 60].astype(np.float64)
            return len(s) and np.sqrt(np.mean(s ** 2)) < thr
        lo = pos
        while lo - 120 > a0 and quiet(lo - 120):
            lo -= 120
        hi = pos
        while hi + 120 < len(audio) and quiet(hi + 120):
            hi += 120
        have = (hi - lo) / SR
        add = int(round(max(0.0, target - have) * SR))
        info.append({'zeichen': ''.join(marks), 'vorher_ms': int(have * 1000), 'plus_ms': int(add * 1000 / SR)})
        if add > 0:
            out.append((pos, add))
    return out, info


def soften(audio, inserts, n=120):
    """an den Einfügestellen 5 ms aus- und einblenden (Signal dort ist fast still), damit nichts knackt"""
    x = audio.copy()
    for pos, _ in inserts:
        x[max(0, pos - n):pos] *= np.linspace(1, 0, min(n, pos))
        x[pos:pos + n] *= np.linspace(0, 1, len(x[pos:pos + n]))
    return x


def vowel_start_word(r):
    d = r['dur']; o = 1 + len(r['lead'])
    return K.SAMPLES_PER_STEP * (int(d[: o + 1].sum()) - K.OFFSET_STEPS)


def peak_energy(seg):
    lf, hf, tot = hum.bands(np.asarray(seg, dtype=np.float64))
    return tot.max()
