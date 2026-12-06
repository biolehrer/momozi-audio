"""Bestehende Wort-/Silbenaufnahme gleich neu erzeugen: Parameter suchen, bis Länge und Verlauf passen (Korrelation > 0,95,
wie trim_vorn.py). Vorsortiert über die Lautdauern des Modells (ohne Decoder)."""
import math
import numpy as np
import lib
from lib import K, P

CAR = {'nian': ['nian4'], 'shuo': ['shuo1'], 'du': ['du2'], 'xie': ['xie3'], 'kan': ['kan4'], 'gen': ['gen1'], 'xue': ['xue2']}


def candidates(ps, mono):
    """(lead_frame, speed, stretch, post, nurton) in plausibler Reihenfolge"""
    c = [('nian', 0.8, 1.0, 260, None)]
    if mono:
        c += [('nian', sp, st, 260, None) for st in (2.0, 1.5) for sp in (0.8, 0.85)]
    c += [('nian', 0.85, 1.0, 220, None), ('nian', 0.9, 1.0, 200, None)]
    # build_ton / build_mehrsilber
    c += [(car, sp, st, 260, None) for car in ('nian', 'shuo', 'du', 'xie') for sp in (0.8, 0.85)
          for st in (1.0, 1.15, 1.3, 1.5, 1.7, 2.0)]
    c += [('gen', 0.85, 2.5, 260, 'ton'), ('gen', 0.8, 2.5, 260, 'ton'), ('shuo', 0.85, 2.5, 260, 'ton'), ('gen', 0.85, 2.0, 260, 'ton')]
    c += [(car, sp, st, 260, 'alle') for car, sp, st in (('gen', 0.85, 1.7), ('gen', 0.85, 2.5), ('gen', 0.8, 2.5),
                                                         ('shuo', 0.85, 1.7), ('shuo', 0.85, 2.5), ('nian', 0.85, 2.5))]
    c += [(car, sp, st, 260, nt) for car in ('nian', 'shuo', 'du', 'xie', 'kan', 'gen', 'xue') for sp in (0.75, 0.8, 0.85)
          for st in (1.5, 1.7, 2.0, 2.3, 2.6) for nt in (None, 'ton')]
    # Anlauf-Raster und Satzrahmen (build_words Stufen 2/3)
    c += [(lead, sp, 1.0, 140, None) for lead, sp in P.GRID]
    c += [(fr, sp, 1.0, 140, None) for fr in P.FRAMES for sp in P.FRAME_SPEEDS]
    seen, out = set(), []
    for x in c:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def lead_of(frame, ps):
    if frame in CAR:
        return P.lead_for(K, CAR[frame], ps)
    if frame in P.FRAMES:
        return P.lead_for(K, P.FRAMES[frame], ps)
    return frame  # ',', '…', ';'


def dec_len(n):
    return math.ceil((n + 4800 + 1105) / 576) * 576


def match(voice, ps, want, tol=None, top=10):
    """-> (Parameter, lib.word-Ergebnis) oder (None, None). Erzeugt höchstens `top` Fassungen voll, die mit der
    geschätzten Länge am nächsten zuerst (sonst dauert eine Silbe mit weiter Toleranz viele Minuten)."""
    mono = sum(ch.isdigit() for ch in ps) == 1
    L = len(want)
    if tol is None:
        tol = 3600 if ps[0] in K.STOPS else 1800 if ps[0] in K.VOICELESS else 1200
    near = []
    for i, (frame, sp, st, post, nt) in enumerate(candidates(ps, mono)):
        lead = lead_of(frame, ps)
        try:
            est = lib.word_len_estimate(voice, ps, lead, sp, st, post, nt)
        except Exception:
            continue
        dl = abs(dec_len(est) - L)
        if dl <= tol:
            near.append((dl // 576, i, (frame, sp, st, post, nt), lead))
    near.sort()
    for _, _, (frame, sp, st, post, nt), lead in near[:top]:
        try:
            r = lib.word(voice, ps, lead, sp, st, post, nt)
        except Exception:
            continue
        y = lib.decode(lib.mp3(r['seg']))
        if lib.same(y, want):
            return (frame, sp, st, post, nt), r
    return None, None
