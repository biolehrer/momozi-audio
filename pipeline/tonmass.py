"""Deutlichkeit des Tonverlaufs je Silbe messen (für Wörter und Sätze), ohne Vorlage einer bestimmten Sprecherin.

Maß je Silbe (Halbtöne, 8 Punkte über den stimmhaften Teil der Silbe, Lage relativ zum Mittel des ganzen Wortes):
  1: hoch und eben  ->  0,5·Lage − Umfang
  2: steigend       ->  Ende − Tiefpunkt
  3: am Wortende Senke (Anfang − Tiefpunkt), sonst tief (−Lage)
  4: fallend        ->  Hochpunkt − Ende
  5: neutral        ->  nicht bewertet
Geteilt durch die typische Streuung je Ton, damit die Töne vergleichbar sind; Wortwert = Mittel der Silben.
Gewertet werden nur Silben im 2. und 4. Ton (Hörprobe 29.11.2026); Ton 1 und 3 wurden durch die Auswahl schlechter.
"""
import numpy as np, parselmouth

import os
F0 = tuple(map(float, os.environ.get('TON_F0', '120,500').split(',')))  # zm_013: TON_F0=60,300

SCALE = {1: 2.0, 2: 3.0, 3: 3.0, 4: 5.0}

def pitch(y16):
    snd = parselmouth.Sound(y16.astype(np.float64), 16000)
    p = snd.to_pitch_ac(time_step=0.005, pitch_floor=F0[0], pitch_ceiling=F0[1])
    f = p.selected_array['frequency']; t = p.xs()
    return t, f

def syllable_contours(y16, spans, sr=24000, pad=0.1):
    """spans: [(start, end, laute)] in Samples bei sr ab Schnittbeginn; Datei hat pad Sekunden Stille davor."""
    t, f = pitch(y16)
    out = []
    for x, y, ph in spans:
        a, b = pad + x / sr, pad + y / sr
        m = (t >= a) & (t <= b) & (f > 0)
        if m.sum() < 6:
            out.append(None); continue
        tt, ff = t[m], f[m]
        out.append(12 * np.log2(np.interp(np.linspace(tt[0], tt[-1], 8), tt, ff) / 235.8))
    return out

def word_score(contours, tones):
    vals = [np.mean(c) for c in contours if c is not None]
    if not vals:
        return -99.0
    mean = float(np.mean(vals)); sc = []
    for i, (c, t) in enumerate(zip(contours, tones)):
        if t in (1, 5) or (t == 3 and i != len(tones) - 1):  # 1. Ton: kaum Gewinn; 3. Ton nur am Wortende (sonst Halbton)
            continue
        if c is None:
            sc.append(-2.0); continue
        if np.max(np.abs(np.diff(c))) > 3.0:  # Messfehler (Oktavsprung)
            sc.append(-2.0); continue
        lev, end = c.mean() - mean, c[-2:].mean()
        if t == 1: v = 0.5 * lev - (c.max() - c.min())
        elif t == 2: v = end - c[:6].min()
        elif t == 3:  # am Wortende: absinken und hörbar wieder steigen (Bio 29.11.: nur fallend klingt wie 4. Ton)
            lo = c[2:7].min(); rise = end - lo
            v = rise + min(c[:2].max() - lo, 2) if rise >= 1.5 else -2.0 * SCALE[3]
        else: v = c[:4].max() - end
        sc.append(v / SCALE[t])
    return float(np.mean(sc)) if sc else 0.0

def spoken_tones(ps):
    return [int(ch) for ch in ps if ch.isdigit()]
