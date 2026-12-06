"""Alle Frauenwörter mit stimmlosem Anlaut auf Brummen messen (hum.screen) -> screen_f_words.json für lists_words.py.
  BEFUND_CSV=<Befundliste.csv> python screen_woerter.py"""
import os
from pathlib import Path
import csv, json, sys, collections
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).parent))
import hum, lib
from lib import K
BASE = os.environ.get('AUDIO_BASE', str(Path(__file__).resolve().parents[2])) + '/'
rows = list(csv.DictReader(open(os.environ['BEFUND_CSV'], encoding='utf-8-sig'), delimiter=';'))
csvhum = {r['Schlüssel'] for r in rows if 'Brummen' in r['Befund'] and r['Stimme'].startswith('Frau') and r['Art'] == 'Wort'}
idx = json.load(open(BASE + 'index.json'))['words']
out = []
for k, e in idx.items():
    if 'v' in e: continue
    n = k.split('|')[1]
    try: ph = K.pinyin_to_phonemes(n)[0]
    except Exception: continue
    if ph not in hum.STOP_PH and ph not in hum.FRIC_PH: continue
    r = hum.screen(sf.read(BASE + e['f'], dtype='float32')[0], ph)
    out.append({'k': k, 'ph': ph, 'r': r, 'csv': k in csvhum})
json.dump(out, open('screen_f_words.json', 'w'), ensure_ascii=False)
def flag(r): return r is not None and ((r['hum_ms'] >= 6 and r['hum_db'] > -40) or r['mix_ms'] >= 6)
c = collections.Counter((o['ph'], flag(o['r']), o['csv']) for o in out)
print('gesamt', len(out), 'flag', sum(flag(o['r']) for o in out), 'csv', sum(o['csv'] for o in out), 'beide', sum(flag(o['r']) and o['csv'] for o in out))
for ph in sorted({o['ph'] for o in out}): print(ph, {f'{a}/{b}': c[(ph, a, b)] for a in (True, False) for b in (True, False)})
