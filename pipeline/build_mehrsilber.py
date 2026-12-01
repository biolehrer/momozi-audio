"""Mehrsilber mit deutlicherem Tonverlauf je Silbe auswählen (fortsetzbar, sharding).

Bio, Hörprobe 29.11.2026: Fassungen mit deutlicherem Ton je Silbe klingen „präziser und natürlicher in Laut und Höhe“.
Kandidaten: natürliche Modellfassungen (Rahmen 念/说/读 × Tempo × leichte Dehnung des Auslauts), keine Tonformung.
Maß: tonmass.word_score über die Silben (Silbengrenzen aus Kokoros Lautdauern, Soll-Ton nach 3.-Ton-Sandhi wie gesprochen).
Vergleichswert ist die bisherige Erzeugung (念, 0,8, ohne Dehnung); ersetzt wird nur, wenn eine sicher gehörte Fassung
mindestens 0,3 besser ist. Nur Wörter der Hauptstimme, die bisher in Stufe 0 (念-Rahmen) entstanden sind.
"""
import argparse, io, json, sys
from pathlib import Path
import soundfile as sf
import ki_aussprache as K, ki_pruefen as P, tonmass as T
from asr import SenseVoice
from kokoro import KModel, KPipeline

CAR = {'nian': ['nian4'], 'shuo': ['shuo1'], 'du': ['du2'], 'gen': ['gen1']}
BASE = ('nian', 0.8, 1.0)
VAR = [('nian', 0.85, 1.0), ('nian', 0.85, 1.15), ('nian', 0.8, 1.15), ('nian', 0.8, 1.3), ('shuo', 0.85, 1.0), ('shuo', 0.85, 1.15),
       ('shuo', 0.8, 1.15), ('shuo', 0.8, 1.3), ('du', 0.85, 1.0), ('du', 0.8, 1.0), ('du', 0.8, 1.3)]
MARGIN = 0.3
# Zweiter Versuch (30.11.): nur die Tonziffern dehnen, Vokale bleiben im normalen Tempo (kein Nachlaut wie bei 中国)
VAR_NT = [('gen', 0.85, 1.7), ('gen', 0.85, 2.5), ('gen', 0.8, 2.5), ('shuo', 0.85, 1.7), ('shuo', 0.85, 2.5), ('nian', 0.85, 2.5)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--repo', default='../momozi-audio'); ap.add_argument('--log', default='out2')
    ap.add_argument('--out', default='out_ms'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int)
    ap.add_argument('--nur', help='Datei mit Schlüsseln (je Zeile), nur diese'); ap.add_argument('--ohne-dehnung', action='store_true')
    ap.add_argument('--nurton', action='store_true'); ap.add_argument('--vergleich', help='JSON {Schlüssel: Tonmaß der Live-Fassung}')
    ap.add_argument('--voice', default='zf_001'); ap.add_argument('--auto-dehnung', action='store_true', help='-uo/-o/-e am Ende ohne Dehnung (sonst Nachlaut), Rest mit'); ap.add_argument('--index', default='index.json', help='index-m.json für die Männerstimme')
    a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
    if sn > 1:
        import torch; torch.set_num_threads(1)
    repo, out = Path(a.repo), Path(a.out); out.mkdir(exist_ok=True)
    idx = json.load(open(repo / a.index, encoding='utf8'))['words']
    words = [json.loads(l) for f in sorted(Path(a.log).glob('words*.jsonl')) for l in open(f, encoding='utf8')]
    words = sorted({w['k'] for w in words if w.get('stufe') == 0 and w['v'] == a.voice and len(w['k'].split('|')[0]) >= 2
                    and w['k'].lower() in idx and 'v' not in idx[w['k'].lower()]})
    if a.nur:
        nur = {l.strip() for l in open(a.nur, encoding='utf8') if l.strip()}; words = [k for k in words if k in nur]
    var = [v for v in VAR if v[2] == 1.0] if a.ohne_dehnung else VAR
    if a.nurton: var = VAR_NT
    ref = json.load(open(a.vergleich, encoding='utf8')) if a.vergleich else {}
    log = out / f'ms.{si}.jsonl'
    done = {json.loads(l)['k'] for f in out.glob('ms.*.jsonl') for l in open(f, encoding='utf8')}
    todo = [k for j, k in enumerate(words) if j % sn == si and k not in done][: a.limit]
    m = KModel(repo_id=K.REPO_ID).eval(); pk = KPipeline(lang_code='z', repo_id=K.REPO_ID, model=m).load_voice(a.voice); sv = SenseVoice()
    print(f'{len(todo)} Mehrsilber offen', file=sys.stderr, flush=True)
    def make(ps, c, sp, st):
        K.LEAD, K.POST_MS = P.lead_for(K, CAR[c], ps), 260
        ini = K.INITIALS
        if a.nurton and st != 1.0: K.INITIALS = set(ini) | {ch for ch in ps if not ch.isdigit()}
        try:
            y = K.synthesize(m, pk, ps, sp, st)
        finally:
            K.LEAD, K.POST_MS = ',', 140; K.INITIALS = ini
        spans = K.LAST_SYLLABLES; b = K.to_mp3(K.tidy(y))
        y16 = P.resample_16k(sf.read(io.BytesIO(b), dtype='float32')[0], K.SAMPLE_RATE)
        return b, y16, T.word_score(T.syllable_contours(y16, spans), T.spoken_tones(ps))
    with open(log, 'a', encoding='utf8') as L:
        for i, k in enumerate(todo):
            s, n = k.split('|'); meta = {'s': s, 'n': n}
            try:
                ps = K.pinyin_to_phonemes(n); _, _, s0 = make(ps, *BASE)
                s0 = max(s0, ref.get(k, s0))
            except Exception as e:
                L.write(json.dumps({'k': k, 'fehler': str(e)}, ensure_ascii=False) + '\n'); continue
            best = (s0 + MARGIN, None, None)
            last = n.split()[-1].rstrip('012345')
            var_k = [v for v in var if v[2] == 1.0] if a.auto_dehnung and last.endswith(('uo', 'o', 'e')) else var
            for v in var_k:
                try:
                    b, y16, sc = make(ps, *v)
                except Exception:
                    continue
                if sc > best[0] and P.heard_well(sv.evaluate([meta], [y16])[0]):
                    best = (sc, '/'.join(map(str, v)), b)
            f = idx[k.lower()]['f']; rec = {'k': k, 'f': f, 'ton_bisher': round(s0, 2), 'ton_neu': round(best[0], 2) if best[1] else None, 'fassung': best[1]}
            if best[1]:
                (out / f).parent.mkdir(parents=True, exist_ok=True); (out / f).write_bytes(best[2])
                rec['d'] = len(sf.read(io.BytesIO(best[2]))[0]) * 1000 // K.SAMPLE_RATE
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(f'{i + 1}/{len(todo)} {k} {rec["fassung"]} {s0:.2f}→{rec["ton_neu"]}', file=sys.stderr, flush=True)

if __name__ == '__main__':
    main()
