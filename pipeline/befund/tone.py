"""Tonverläufe je Silbe messen und gegen Mindestregeln prüfen (Prüfbericht 06.12.2026, Abschnitt 2 und 11.3).
Halbtöne relativ zur Stimmmitte (zf_001 243 Hz, zm_013 95 Hz, Median über 300 Wortdateien), 10 Punkte je Silbe über den
stimmhaften Teil; die ersten 15 % zählen nicht (nach stimmlosem Anlaut ist die Tonhöhe kurz erhöht)."""
import numpy as np, parselmouth

CENTER = {'zf_001': 243.0, 'zm_013': 95.2}
RANGE = {'zf_001': (120, 450), 'zm_013': (60, 260)}


def center(voice):
    return CENTER.get(voice, 243.0 if voice.startswith('zf') else 95.2)


def st(f, voice):
    return 12 * np.log2(np.asarray(f) / center(voice))


def contour_from(t, f, a, b, n=10):
    m = (t >= a) & (t <= b) & (f > 0)
    if m.sum() < 5:
        return None
    tt, ff = t[m], f[m]
    # Oktavfehler falten (mehr als 9 Halbtöne vom Median der Silbe), dann 3-Punkt-Median
    s_ = 12 * np.log2(ff / np.median(ff))
    ff = np.where(s_ > 9, ff / 2, np.where(s_ < -9, ff * 2, ff))
    if len(ff) >= 3:
        ff = np.concatenate([[ff[0]], np.median(np.stack([ff[:-2], ff[1:-1], ff[2:]]), axis=0), [ff[-1]]])
    lo = tt[0] + 0.15 * (tt[-1] - tt[0])
    k = tt >= lo
    tt, ff = tt[k], ff[k]
    if len(tt) < 4:
        return None
    return np.interp(np.linspace(tt[0], tt[-1], n), tt, ff)


def audio_contours(y, spans_s, voice, sr=24000):
    """y: dekodiertes Audio, spans_s: [(von, bis)] Silbengrenzen in Sekunden (Abspielzeit)"""
    lo, hi = RANGE.get(voice, (120, 450) if voice.startswith('zf') else (60, 260))
    p = parselmouth.Sound(np.asarray(y, dtype=np.float64), sr).to_pitch_ac(time_step=0.005, pitch_floor=lo, pitch_ceiling=hi)
    f = p.selected_array['frequency']; t = p.xs()
    out = []
    for a, b in spans_s:
        c = contour_from(t, f, a, b)
        out.append(None if c is None else st(c, voice))
    return out


def pred_contours(f0, dur, syl_tokens, voice):
    """F0 des Modells (2 Werte je Schritt) -> Konturen je Silbe; syl_tokens: [(erstes Token, letztes Token+1)]"""
    cum = np.concatenate([[0], np.cumsum(dur)])
    t = np.arange(len(f0)) * 0.0125
    out = []
    for x, y in syl_tokens:
        a, b = cum[x] * 0.025, cum[y] * 0.025
        c = contour_from(t, np.where(f0 > 40, f0, 0), a, b)
        out.append(None if c is None else st(c, voice))
    return out


def check(cs, tones, voice, durs=None, final=True):
    """-> Liste der verletzten Regeln (leer = in Ordnung) und Kennwerte. tones: gesprochene Töne (nach Tonwechsel)."""
    bad, m = [], {}
    n = len(tones)
    for i, (c, tn) in enumerate(zip(cs, tones)):
        last = i == n - 1
        if c is None:
            if tn != 5:
                bad.append(f's{i}:keine_messung')
            continue
        if np.max(np.abs(np.diff(c))) > 5.0:
            bad.append(f's{i}:sprung'); continue
        if tn == 1:
            drop = float(c[1:].max() - c[np.argmax(c[1:]) + 1:].min()) if len(c) > 2 else 0.0
            sag = float(c[2:5].mean() - c[-3:].mean())
            # Anstieg gegen den Median der ersten Hälfte: ein einzelner tiefer Punkt direkt nach l/m/n/r zählt nicht,
            # ein Beginn tief mit durchgehendem Anstieg (Bericht 5.1: 4–9 HT) schon
            rise = float(c[-3:].mean() - np.median(c[:5]))
            spread = float(c[1:].max() - c[1:].min())
            m[f's{i}_t1_fall'] = round(drop, 1); m[f's{i}_t1_sack'] = round(sag, 1); m[f's{i}_t1_steig'] = round(rise, 1)
            if drop > 2.5 or (last and n > 1 and sag > 2.0):
                bad.append(f's{i}:t1_faellt')
            if rise > 3.0:
                bad.append(f's{i}:t1_steigt')
            if spread > 4.5:  # 1. Ton soll eben sein, keine Senke mit Wiederanstieg
                bad.append(f's{i}:t1_uneben')
        elif tn == 2:
            lo = float(c[:7].min()); rise = float(c[-2:].mean() - lo); dip = float(c[0] - lo)
            m[f's{i}_t2_steig'] = round(rise, 1); m[f's{i}_t2_senke'] = round(dip, 1)
            if rise < 2.5:
                bad.append(f's{i}:t2_steigt_kaum')
            if dip > 4.0:
                bad.append(f's{i}:t2_faellt_erst')
        elif tn == 3:
            if last:  # voller 3. Ton
                lo = float(c[2:8].min()); rise = float(c[-2:].mean() - lo); top = float(c[:2].mean())
                m[f's{i}_t3_anfang'] = round(top, 1); m[f's{i}_t3_steig'] = round(rise, 1)
                if top > 3.0:
                    bad.append(f's{i}:t3_beginnt_hoch')
                if rise < 1.5:
                    bad.append(f's{i}:t3_ohne_anstieg')
                if float(c[:3].max() - lo) < 1.0 and rise > 3.0:
                    bad.append(f's{i}:t3_ohne_senke')
            # halber 3. Ton im Wort: nicht bewertet (Übergang zum Folgeton steigt natürlich an)
        elif tn == 4:
            fall = float(c[:4].max() - c[-2:].mean()); rer = float(c[-1] - c[5:9].min())
            m[f's{i}_t4_fall'] = round(fall, 1); m[f's{i}_t4_wieder'] = round(rer, 1)
            if fall < 4.0:
                bad.append(f's{i}:t4_faellt_kaum')
            if rer > 2.5:
                bad.append(f's{i}:t4_steigt_wieder')
        elif tn == 5 and i > 0 and cs[i - 1] is not None:
            prev = cs[i - 1]; pt = tones[i - 1]
            own = float(c[-1] - c[0])
            m[f's{i}_t5_verlauf'] = round(own, 1)
            if own > 2.0:
                bad.append(f's{i}:t5_steigt')
            if pt in (1, 2, 4) and float(c.mean() - prev[-3:].mean()) > 1.0:
                bad.append(f's{i}:t5_zu_hoch')
            if durs is not None and durs[i - 1] > 0:
                ratio = durs[i] / durs[i - 1]; m[f's{i}_t5_laenge'] = round(ratio, 2)
                if ratio > 1.1:
                    bad.append(f's{i}:t5_lang')
    return bad, m
