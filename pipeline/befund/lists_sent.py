"""Satzliste für job_sent.py (todo_sent.tsv): Satzzeichen in der Zeile, 3. Ton am Satzanfang (zf_001), Brummen.
  BEFUND_CSV=<Befundliste.csv> python lists_sent.py"""
import os
from pathlib import Path
import csv, json, re, sys, collections
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, soundfile as sf
import hum, lib, job_sent
from lib import K
BASE = os.environ.get('AUDIO_BASE', str(Path(__file__).resolve().parents[2])) + '/'
rows = list(csv.DictReader(open(os.environ['BEFUND_CSV'], encoding='utf-8-sig'), delimiter=';'))
csvhum = {(r['Stimme'][:4], r['Schlüssel']) for r in rows if 'Brummen' in r['Befund'] and r['Art'] == 'Satz'}
todo, why = [], collections.Counter()
for v, name in (('f', 'index.json'), ('m', 'index-m.json')):
    S = json.load(open(BASE + name))['sentences']
    for sid, e in S.items():
        p = e['p']; voice = e.get('v') or ('zf_001' if v == 'f' else 'zm_013')
        inner = bool(re.search(r'\s[,.?!:;]\s+\S', p))
        init3 = voice == 'zf_001' and job_sent.first_tone(p) == 3
        ps0 = lib.satz.sentence_phonemes(p)[0][0]
        h = False
        if ps0 in hum.STOP_PH or ps0 in hum.FRIC_PH:
            r = hum.screen(sf.read(BASE + e['f'], dtype='float32')[0], ps0)
            h = r is not None and ((r['hum_ms'] >= 10 and r['hum_db'] > -35) or (voice == 'zf_001' and r['mix_ms'] >= 10))
        h = h or ((('Frau' if v == 'f' else 'Mann'), sid) in csvhum)
        if inner or init3 or h:
            todo.append((v, sid)); why[(v, inner, init3, h)] += 1
print(len(todo)); [print(k, n) for k, n in sorted(why.items())]
# Satzanfang im 3. Ton zuerst (längste), dann Rest; gemischt auf Shards verteilt
json.dump(sorted(f'{v}:{s}' for v, s in todo if why), open('dehum_ok.json', 'w')) if False else None
open('todo_sent.tsv', 'w').write(''.join(f'{v}\t{s}\n' for v, s in todo))
