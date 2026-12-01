"""Einsilber nachschärfen: länger und mit deutlicherem Tonverlauf, ohne Nachbearbeitung der Tonhöhe (fortsetzbar, sharding).

Blindtests 28.11.2026 (Bio): Am natürlichsten klingt eine Silbe, die das Modell selbst länger spricht (Auslaut gedehnt);
nachträglich geformte Tonhöhe (PSOLA) klang künstlich/rauschend und wird nicht verwendet.
Je Einsilber der Primärstimme: bisherige Datei (<in>, Trägersatz „念 …“) plus Varianten Trägersatz × Dehnung × Tempo.
Gewählt wird unter den sicher gehörten Varianten (SenseVoice nach MP3), deren Klangwert (DNSMOS SIG) nicht schlechter ist
als der der bisherigen Datei, die mit dem Tonverlauf am nächsten an der echten Sprecherin (tonform.TEMPLATE).
"""
import argparse, io, json, shutil, sys
from pathlib import Path
import numpy as np, soundfile as sf, parselmouth
import ki_aussprache as K, ki_pruefen as P, tonform
from asr import SenseVoice
from speechmos import dnsmos
from kokoro import KModel, KPipeline

REF_HZ = 235.8  # mittlere Einsilber-Tonhöhe von zf_001 (念-Trägersatz)
REF_HZ_M = 118.0  # grob für zm_013 (Satz-Median 111 Hz), nur Protokoll
CARRIERS = {'nian': ['nian4'], 'shuo': ['shuo1']}
VARIANTS = [(c, sp, st) for c in CARRIERS for st in (1.5, 2.0) for sp in (0.8, 0.85)]
# --fest: feste Reihenfolge nach Bios Blindtest 3 (V5 = 念, Tempo 0.8, Auslaut doppelt so lang, gewann bei 5 von 6 Wörtern);
# die erste sicher gehörte Fassung gilt, sonst die bisherige Datei. Der Tonabstand wird nur noch protokolliert,
# weil er beim Hören nicht mit Bios Urteil übereinstimmte (er bestrafte gerade die gedehnten 4. Töne).
FIXED = [('nian', 0.8, 2.0), ('nian', 0.85, 2.0), ('nian', 0.8, 1.5), ('nian', 0.85, 1.5)]

def tone_dist(y16, tone):
    """Abstand des Tonverlaufs zur Vorlage (Halbtöne): Form (ohne Mittelwert) + halbes Gewicht für die Lage."""
    c = tonform.core_interval(parselmouth.Sound(y16.astype(np.float64), 16000))
    if c is None:
        return 99.0, 0.0
    t0, t1, tt, ff = c
    st = 12 * np.log2(np.interp(np.linspace(t0, t1, 10), tt, ff) / REF_HZ); tp = np.array(tonform.TEMPLATE[tone])
    shape = np.sqrt(np.mean(((st - st.mean()) - (tp - tp.mean())) ** 2))
    return float(shape + 0.5 * abs(st.mean() - tp.mean())), t1 - t0

def judge(sv, meta, b, tone):
    y16 = P.resample_16k(sf.read(io.BytesIO(b), dtype='float32')[0], K.SAMPLE_RATE)
    r = sv.evaluate([meta], [y16])[0]
    d, kern = tone_dist(y16, tone)
    return {'ok': P.heard_well(r), 'r': r, 'ton': round(d, 2), 'kern': round(kern, 2), 'sig': round(float(dnsmos.run(y16, 16000)['sig_mos']), 3)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', default='out2'); ap.add_argument('--out', default='out3')
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int); ap.add_argument('--fest', action='store_true')
    ap.add_argument('--voice', default='zf_001')
    a = ap.parse_args()
    global REF_HZ
    if a.voice != 'zf_001': REF_HZ = REF_HZ_M  # nur fürs Protokoll (Tonabstand)
    si, sn = map(int, a.shard.split('/'))
    if sn > 1:
        import torch; torch.set_num_threads(1)
    inp, out = Path(a.inp), Path(a.out); out.mkdir(exist_ok=True)
    words = [json.loads(l) for f in sorted(inp.glob('words*.jsonl')) for l in open(f, encoding='utf8')]
    mono = [w for w in words if len(w['k'].split('|')[0]) == 1 and w['v'] == a.voice and w['k'][-1] in '1234']
    log = out / (f'einsilber.{si}.jsonl' if sn > 1 else 'einsilber.jsonl')
    done = {json.loads(l)['k'] for f in out.glob('einsilber*.jsonl') for l in open(f, encoding='utf8')}
    todo = [w for j, w in enumerate(mono) if j % sn == si and w['k'] not in done][: a.limit]
    m = KModel(repo_id=K.REPO_ID).eval(); pk = KPipeline(lang_code='z', repo_id=K.REPO_ID, model=m).load_voice(a.voice)
    sv = SenseVoice(); print(f'{len(todo)} Einsilber offen', file=sys.stderr)
    with open(log, 'a', encoding='utf8') as L:
        for i, w in enumerate(todo):
            s, n = w['k'].split('|'); ps = K.pinyin_to_phonemes(n); tone = int(n[-1]); meta = {'s': s, 'n': n}
            base_b = (inp / w['f']).read_bytes(); base = judge(sv, meta, base_b, tone)
            cands = [('bisher', None, None, base_b, base)]
            for c, sp, st in (FIXED if a.fest else VARIANTS):
                K.LEAD, K.POST_MS = P.lead_for(K, CARRIERS[c], ps), 260
                try:
                    y = K.synthesize(m, pk, ps, sp, st)
                except Exception:
                    continue
                finally:
                    K.LEAD, K.POST_MS = ',', 140
                b = K.to_mp3(K.tidy(y)); cands.append((c, sp, st, b, judge(sv, meta, b, tone)))
                if a.fest and cands[-1][4]['ok']:
                    break
            if a.fest:
                c, sp, st, b, j = cands[-1] if cands[-1][4]['ok'] else cands[0]
            else:
                good = [x for x in cands if x[4]['ok'] and x[4]['sig'] >= base['sig'] - 0.05] or [cands[0]]
                c, sp, st, b, j = min(good, key=lambda x: x[4]['ton'])
            (out / w['f']).parent.mkdir(parents=True, exist_ok=True); (out / w['f']).write_bytes(b)
            d = len(sf.read(io.BytesIO(b))[0]) * 1000 // K.SAMPLE_RATE
            rec = {**w, 'd': d, 'einsilber': c, 'tempo2': sp, 'dehnung': st, 'tonabstand': j['ton'], 'tonabstand_bisher': base['ton'],
                   'kern': j['kern'], 'sig': j['sig'], 'sv': j['r']['asr'], 'ok': j['ok'] or w['ok']}
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(f"{i + 1}/{len(todo)} {s} {c} {st} ton {base['ton']}→{j['ton']}", file=sys.stderr, flush=True)

if __name__ == '__main__':
    main()
