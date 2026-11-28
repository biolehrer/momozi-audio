"""Zweitprüfung aller erzeugten Wort-Dateien mit Whisper large-v3-turbo (fortsetzbar), danach Bericht.

  .venv/bin/python pruefe_whisper.py --out out           # prüft out/words*.jsonl -> out/whisper.jsonl
  .venv/bin/python pruefe_whisper.py --out out --bericht # nur Bericht: Fälle zur Kontrolle von Hand
Kontrolle von Hand: beide Erkenner hören das Wort nicht sicher (vorrangig), oder nur einer (bei Einsilbern ist Whisper
unzuverlässig, siehe Übergabe), oder Vorlaut.
"""
import argparse, json, sys
from pathlib import Path
import ki_pruefen as P


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='out'); ap.add_argument('--bericht', action='store_true')
    ap.add_argument('--alle', action='store_true', help='alle Wörter prüfen (sonst nur unsichere: nicht erkannt oder erst ab Stufe 2 erkannt)')
    a = ap.parse_args(); out = Path(a.out)
    words = [json.loads(l) for fn in sorted(out.glob('words*.jsonl')) for l in open(fn, encoding='utf8')]
    words = [w for w in words if 'f' in w and (a.alle or not w['ok'] or w['stufe'] >= 2)]
    wl = out / 'whisper.jsonl'
    done = {json.loads(l)['k']: json.loads(l) for l in open(wl, encoding='utf8')} if wl.exists() else {}
    if not a.bericht:
        from asr import ASR
        asr = ASR(batch=8)
        todo = [w for w in words if w['k'] not in done]
        with open(wl, 'a', encoding='utf8') as L:
            for b in range(0, len(todo), 8):
                its = todo[b:b + 8]
                metas = [{'s': w['k'].split('|')[0], 'n': w['k'].split('|')[1]} for w in its]
                for w, r in zip(its, asr.evaluate(metas, [P.load_16k(out / w['f']) for w in its])):
                    rec = {'k': w['k'], 'asr': r['asr'], 'cls': r['cls'], 'ok': P.heard_well(r), 'delta': r['delta']}
                    done[w['k']] = rec; L.write(json.dumps(rec, ensure_ascii=False) + '\n')
                L.flush(); print(f'{len(done)}/{len(words)}', file=sys.stderr, flush=True)
    both, one, n1 = [], [], 0
    for w in words:
        x = done.get(w['k'])
        if not x: continue
        if not w['ok'] and not x['ok']: both.append((w, x))
        elif not w['ok'] or not x['ok']: one.append((w, x))
    print(f"geprüft: {len(done)}  beide sicher: {len(done) - len(both) - len(one)}  nur einer: {len(one)}  keiner: {len(both)}")
    with open(out / 'kontrolle.tsv', 'w', encoding='utf8') as f:
        f.write('prio\twort\tpinyin\tdatei\tstimme\tsensevoice\twhisper\n')
        for prio, rows in (('1', both), ('2', one)):
            for w, x in rows:
                s, n = w['k'].split('|'); f.write(f"{prio}\t{s}\t{n}\t{w['f']}\t{w['v']}\t{w['sv']}\t{x['asr']}\n")


if __name__ == '__main__':
    main()
