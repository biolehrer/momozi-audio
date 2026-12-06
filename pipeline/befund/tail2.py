"""Folgesilben-Schnitt, zweite Fassung (Hörprobe 06.12.): letzte Silbe gedehnt (Tempo je Laut), Schnitt am Beginn der
Verschlusspause der Folgesilbe (他: t), nicht fest 30 ms nach der Lautgrenze."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import lib, post, job_ton as J
from lib import K, SR

TAILS = {'ta': 'ta1', 'ba': 'ba5'}


def synth_tail(voice, ps, car='nian', sp=0.8, last=1.0, tail='ta', quick=1.0, digit=False):
    lead = lib.P.lead_for(K, J.CAR[car], ps)
    tl = K.pinyin_to_phonemes(TAILS[tail])
    full = lead + ps + tl + K.TAIL
    s = torch.full((1, len(full) + 2), float(sp))
    # letzte Silbe: alles nach dem Anlaut langsamer (Dehnung), leichte Silben ggf. schneller
    digs = [i for i, ch in enumerate(ps) if ch.isdigit()]
    s0 = digs[-2] + 1 if len(digs) > 1 else 0
    for j in range(s0, len(ps)):
        if ps[j] not in K.INITIALS and (digit or not ps[j].isdigit()):
            s[0, 1 + len(lead) + j] = sp / last * (quick if ps[digs[-1]] == '5' else 1.0)
    audio, dur = lib.run(voice, full, s)
    off = lambda n: lib.STEP * (int(dur[:n].sum()) - K.OFFSET_STEPS)
    start = off(1 + len(lead)); end = off(1 + len(lead) + len(ps))
    a = lib.onset_cut(audio, ps[0], start)
    # Verschlusspause der Folgesilbe suchen: leisester Bereich zwischen Wortende -20 ms und +120 ms
    db = post.frame_db(audio[a:], 120)  # 5-ms-Rahmen
    i0 = max(0, (end - a - int(0.02 * SR)) // 120); i1 = min(len(db), (end - a + int(0.12 * SR)) // 120)
    seg_db = db[i0:i1]
    quiet = np.where(seg_db < -35)[0]
    if len(quiet):
        cut = a + (i0 + quiet[0]) * 120 + 120  # erster leiser Rahmen + 5 ms
        how = 'pause'
    else:
        cut = a + (i0 + int(np.argmin(seg_db))) * 120 + 60
        how = 'minimum'
    seg = audio[a:cut].copy()
    n = int(0.012 * SR); seg[-n:] *= np.linspace(1, 0, n)
    spans = []
    for x, y in J.syl_tokens(ps, lead):
        spans.append((off(x) - a, min(off(y), cut) - a))
    return dict(audio=audio, dur=dur, a=a, b=cut, seg=seg, spans=spans, lead=lead, start=start, how=how,
                cut_after_ms=(cut - end) * 1000 / SR)
