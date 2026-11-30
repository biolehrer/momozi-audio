"""Alle Wort-Audios mit einer Primärstimme erzeugen (fortsetzbar).

Je Wort: Primärstimme im Trägersatz „念 …“, Tempo 0,8, Schnitt an der Wortgrenze. Hört die schnelle Prüfung
(SenseVoice, nach MP3-Kodierung) das Wort nicht sicher, folgen Varianten in dieser Reihenfolge:
  1. Trägersatz mit Tempo 0,85 / 0,9   2. Anlauf × Tempo (Momozì-Verfahren)   3. Satzrahmen („我说 …“, „这是 …“)
  4. Ausweichstimmen (Trägersatz, Raster, Rahmen)
Eine Stufe wird nur betreten, wenn noch keine Variante sicher gehört wird (Wort oder Silben samt Ton, ohne Vorlaut). Behalten wird die beste Variante
(Rangfolge aus ki_pruefen.rank); bei Gleichstand gewinnt die Primärstimme. Danach prüft pruefe_whisper.py alle Dateien.

  .venv/bin/python build_words.py --voice zf_001 --out out [--limit N] [--words woerter.json]
Ergebnis: out/<stufe>/<datei>.mp3 und out/words.jsonl (eine Zeile je Wort, Grundlage für index.json)
"""
import argparse, io, json, sys
from pathlib import Path
import soundfile as sf
import ki_aussprache as K, ki_pruefen as P
from asr import SenseVoice
from kokoro import KModel, KPipeline

OTHER = ('zf_092', 'zm_009', 'zf_007')
OTHER_M = ('zm_096', 'zm_011', 'zm_033')  # Ausweich für die Männerstimme: nur Männerstimmen (Hörvergleich 30.11.)
# Trägersatz „念 …“ (lies …): das Wort wird als Satzende gesprochen und an der Wortgrenze herausgeschnitten.
# Blindtest 28.11.2026: klar bevorzugt vor dem alleinstehenden Wort (ruhiger, natürlicherer Ton); Tempo 0,8 am liebsten.
CARRIER = ['nian4']


def file_id(s, n):
    return '-'.join(f'{ord(c):x}' for c in s) + '_' + n.lower().replace(' ', '').replace('ü', 'v').replace('u:', 'v')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voice', default='zf_001'); ap.add_argument('--out', default='out')
    ap.add_argument('--words', default='hsk_levels.json'); ap.add_argument('--limit', type=int)
    ap.add_argument('--shard', default='0/1', help='i/n: nur jedes n-te Wort ab i (parallele Prozesse mit je 1 Thread)')
    a = ap.parse_args()
    words = json.load(open(a.words, encoding='utf8'))  # {"你好|ni3 hao3": stufe}
    si, sn = map(int, a.shard.split('/'))
    if sn > 1:
        import torch; torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = out / ('words.jsonl' if sn == 1 else f'words.{si}.jsonl')
    done = {json.loads(l)['k'] for p in out.glob('words*.jsonl') for l in open(p, encoding='utf8')}
    model = KModel(repo_id=K.REPO_ID).eval(); pipe = KPipeline(lang_code='z', repo_id=K.REPO_ID, model=model)
    others = [v for v in (OTHER_M if a.voice.startswith('zm') else OTHER) if v != a.voice]
    packs = {v: pipe.load_voice(v) for v in (a.voice, *others)}
    sv = SenseVoice()
    todo = [k for j, k in enumerate(words) if j % sn == si and k not in done][: a.limit]
    print(f'{len(todo)} Wörter offen', file=sys.stderr)
    with open(log, 'a', encoding='utf8') as L:
        for i, k in enumerate(todo):
            s, n = k.split('|'); lvl = words[k]; meta = {'s': s, 'n': n}
            try:
                ps = K.pinyin_to_phonemes(n)
            except Exception as e:
                L.write(json.dumps({'k': k, 'err': str(e)}, ensure_ascii=False) + '\n'); continue
            frames = [P.lead_for(K, fr, ps) for fr in P.FRAMES.values()]
            nian = P.lead_for(K, CARRIER, ps)
            stages = [[(a.voice, nian, 0.8, 260)],
                      [(a.voice, nian, 0.85, 220), (a.voice, nian, 0.9, 200)],
                      [(a.voice, l, sp, 140) for l, sp in P.GRID],
                      [(a.voice, f, sp, 140) for f in frames for sp in P.FRAME_SPEEDS],
                      [(v, nian, sp, post) for v in others for sp, post in ((0.8, 260), (0.85, 220))]
                      + [(v, l, sp, 140) for v in others for l, sp in P.GRID] + [(v, f, sp, 140) for v in others for f in frames for sp in P.FRAME_SPEEDS]]
            cands = []
            for st, stage in enumerate(stages):
                batch = []
                for v, lead, sp, post in stage:
                    K.LEAD, K.POST_MS = lead, post
                    try:
                        b = K.to_mp3(K.tidy(K.synthesize(model, packs[v], ps, sp)))
                    except Exception as e:
                        continue
                    finally:
                        K.LEAD, K.POST_MS = ',', 140
                    batch.append((v, lead, sp, post, st, b))
                heard = [P.resample_16k(sf.read(io.BytesIO(x[-1]), dtype='float32')[0], K.SAMPLE_RATE) for x in batch]
                cands += [(*x, r) for x, r in zip(batch, sv.evaluate([meta] * len(batch), heard))]
                if any(P.heard_well(c[-1]) for c in cands):  # Wort oder Silben samt Ton gehört
                    break
            v, lead, sp, post, st, b, r = max(cands, key=lambda c: (P.rank(c[-1]), c[0] == a.voice, -c[4]))
            f = (f'hsk{lvl}' if isinstance(lvl, int) else lvl) + f'/{file_id(s, n)}.mp3'
            (out / f).parent.mkdir(exist_ok=True); (out / f).write_bytes(b)
            dur = len(sf.read(io.BytesIO(b))[0]) * 1000 // K.SAMPLE_RATE
            L.write(json.dumps({'k': k, 'f': f, 'd': dur, 'v': v, 'stufe': st, 'tempo': sp, 'rahmen': 'nian' if lead == nian else lead not in ',…;', 'ausklang': post,
                                'sv': r['asr'], 'ok': P.heard_well(r), 'cls': r['cls'], 'prevoice': r['prevoice']}, ensure_ascii=False) + '\n')
            L.flush()
            print(f'{i + 1}/{len(todo)} {s} {"ok" if P.heard_well(r) else "??"} {v} Stufe {st}', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
