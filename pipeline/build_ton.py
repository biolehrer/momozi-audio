"""Einsilber mit deutlicherem Tonverlauf auswählen (fortsetzbar, sharding).

Bio, Hörprobe 29.11.2026: Unter natürlichen Modellfassungen (Rahmen 念/说/读/写 × Tempo 0,8/0,85 × Dehnung des Auslauts 1,3–2,0)
klingt die mit dem stärksten Anstieg (2. Ton) bzw. Fall (4. Ton) besser als die bisherige. Keine nachträgliche Tonformung.
Maß je Ton (Halbtöne, 10 Punkte über den stimmhaften Kern):
  2: Ende − Tiefpunkt   4: Hochpunkt − Ende
  1: −(Umfang) − |Ende − Anfang| (eben, nicht fallend), Fassung nie kürzer als die bisherige
  3: Anstieg am Ende + Senke (höchstens 2), nur wenn der Anstieg ≥ 1,5 Halbtöne ist; Dehnung mindestens 1,5,
     sonst klingt das Ende abgehackt (Bio 29.11.: 水, 很 mit 1,3/1,0 zu kurz)
  Erster Versuch für 1/3 (Senke ohne Anstieg, nur eben) klang schlechter und wurde verworfen.
Kurven mit Sprüngen > 2,5 Halbtöne zwischen Nachbarpunkten gelten als Messfehler. Die bisherige Datei bleibt, wenn keine
sicher gehörte Fassung mindestens 0,5 Halbtöne besser ist.
"""
import argparse, io, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, parselmouth
import ki_aussprache as K, ki_pruefen as P, tonform
from asr import SenseVoice
from kokoro import KModel, KPipeline

CAR = {'nian': ['nian4'], 'shuo': ['shuo1'], 'du': ['du2'], 'xie': ['xie3']}
VAR = [(c, sp, st) for c in CAR for sp in (0.8, 0.85) for st in (1.0, 1.15, 1.3, 1.5, 1.7, 2.0)]  # 1.0/1.15 seit 01.12. (Männerstimme)
CAR_V = {**CAR, 'kan': ['kan4'], 'gen': ['gen1'], 'xue': ['xue2']}
VAR_V = [(c, sp, st) for c in CAR_V for sp in (0.75, 0.8, 0.85) for st in (1.5, 1.7, 2.0, 2.3, 2.6)]
NURTON = [('gen', 0.85, 2.5), ('gen', 0.8, 2.5), ('shuo', 0.85, 2.5), ('gen', 0.85, 2.0)]
KEEP = {'人|ren2'}  # Bio: gedehnt verwaschen, bleibt alte Fassung

import os
NACHLAUF = os.environ.get('TON_NACHLAUF') == '1'
SPRUNG = float(os.environ.get('TON_SPRUNG', '2.5'))  # größter Sprung zwischen Messpunkten (Halbtöne)

def contour(y16):
    c = tonform.core_interval(parselmouth.Sound(y16.astype(np.float64), 16000))
    if c is None:
        return None
    t0, t1, tt, ff = c
    st = 12 * np.log2(np.interp(np.linspace(t0, t1, 10), tt, ff) / 235.8)
    return None if np.max(np.abs(np.diff(st))) > SPRUNG else st

def score(st, tone):
    if st is None:
        return -99.0
    if NACHLAUF and tone in (1, 4) and st[-1] - st[5:9].min() > 1.0:
        return -99.0  # Hauch/Nachlaut am Ende hebt die Tonhöhe wieder (Bio 01.12.: 是 klang wie 3. Ton, 书 mit „e“ hinten)
    end = st[-2:].mean()
    if tone == 2: return float(end - st[:7].min())
    if tone == 4: return float(st[:5].max() - end)
    if tone == 1: return float(-(st.max() - st.min()) - abs(st[-2:].mean() - st[:2].mean()))
    lo = st[2:8].min(); rise = end - lo  # 3. Ton: muss absinken UND am Ende hörbar wieder steigen
    return float(rise + min(st[:3].max() - lo, 2)) if rise >= 1.5 else -99.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--repo', default='../momozi-audio'); ap.add_argument('--out', default='out_ton')
    ap.add_argument('--toene', default='24'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int); ap.add_argument('--nur')
    ap.add_argument('--nurton', action='store_true', help='nur die Tonziffer dehnen, feste Reihenfolge (Bio 30.11.: 我 Fassung B)')
    ap.add_argument('--vokal', action='store_true', help='nur Silben ohne Anfangskonsonant (w, y, Vokal), mehr Fassungen')
    ap.add_argument('--max-dehnung', type=float, default=9); ap.add_argument('--ohne-vokal', action='store_true', help='Silben ohne Anfangskonsonant auslassen (die bekommen --vokal --nurton)')
    ap.add_argument('--voice', default='zf_001'); ap.add_argument('--index', default='index.json', help='index-m.json für die Männerstimme')
    a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
    if sn > 1:
        import torch; torch.set_num_threads(1)
    repo, out = Path(a.repo), Path(a.out); out.mkdir(exist_ok=True)
    idx = json.load(open(repo / a.index, encoding='utf8'))['words']
    mono = sorted(k for k, v in idx.items() if len(k.split('|')[0]) == 1 and 'v' not in v and k[-1] in a.toene and k not in KEEP)
    if a.vokal: mono = [k for k in mono if k.split('|')[1][0] in 'wyaeo']
    elif a.ohne_vokal: mono = [k for k in mono if k.split('|')[1][0] not in 'wyaeo']
    car, var = (CAR_V, VAR_V) if a.vokal else (CAR, VAR)
    if a.nurton: var = NURTON
    if a.nur: mono = [k for k in mono if k in a.nur.split(',')]
    log = out / f'ton.{si}.jsonl'
    done = {json.loads(l)['k'] for f in out.glob('ton.*.jsonl') for l in open(f, encoding='utf8')}
    todo = [k for j, k in enumerate(mono) if j % sn == si and k not in done][: a.limit]
    m = KModel(repo_id=K.REPO_ID).eval(); pk = KPipeline(lang_code='z', repo_id=K.REPO_ID, model=m).load_voice(a.voice); sv = SenseVoice()
    with open(log, 'a', encoding='utf8') as L:
        for i, k in enumerate(todo):
            s, n = k.split('|'); tone = int(n[-1]); ps = K.pinyin_to_phonemes(n); meta = {'s': s, 'n': n}
            live = (repo / idx[k]['f']).read_bytes()
            s0 = score(contour(P.resample_16k(sf.read(io.BytesIO(live), dtype='float32')[0], K.SAMPLE_RATE)), tone)
            best = (s0 + (0.0 if a.nurton else 0.5), None, None)
            live_y = sf.read(io.BytesIO(live), dtype='float32')[0]
            for c, sp, st in var:
                if (tone == 3 and st < 1.5) or st > a.max_dehnung:
                    continue
                K.LEAD, K.POST_MS = P.lead_for(K, car[c], ps), 260
                try:
                    ini = K.INITIALS
                    if a.nurton: K.INITIALS = set(ini) | set(ps[:-1])
                    y = K.synthesize(m, pk, ps, sp, st)
                except Exception:
                    continue
                finally:
                    K.LEAD, K.POST_MS = ',', 140; K.INITIALS = ini
                b = K.to_mp3(K.tidy(y)); y16 = P.resample_16k(sf.read(io.BytesIO(b), dtype='float32')[0], K.SAMPLE_RATE)
                if tone == 1 and len(y) + 2 * int(0.1 * K.SAMPLE_RATE) < len(live_y):
                    continue  # 1. Ton nie kürzer als bisher
                sc = score(contour(y16), tone)
                if (sc >= best[0] if a.nurton else sc > best[0]) and P.heard_well(sv.evaluate([meta], [y16])[0]):
                    best = (sc, f'{c}/{sp}/{st}', b)
                    if a.nurton: break
            rec = {'k': k, 'f': idx[k]['f'], 'ton_bisher': round(s0, 2), 'ton_neu': round(best[0], 2) if best[1] else None, 'fassung': best[1]}
            if best[1]:
                (out / idx[k]['f']).parent.mkdir(parents=True, exist_ok=True); (out / idx[k]['f']).write_bytes(best[2])
                rec['d'] = len(sf.read(io.BytesIO(best[2]))[0]) * 1000 // K.SAMPLE_RATE
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(f'{i + 1}/{len(todo)} {k} {rec["fassung"]} {s0:.1f}→{rec["ton_neu"]}', file=sys.stderr, flush=True)

if __name__ == '__main__':
    main()
