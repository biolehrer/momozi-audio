"""Wort-/Silbenlisten für job_ton.py (todo_ton.tsv) und job_hum.py (todo_hum.tsv) aus der Befundliste und screen_f_words.json.
  BEFUND_CSV=<Befundliste.csv> python lists_words.py"""
import os
from pathlib import Path
import csv, json, collections
B = os.environ.get('AUDIO_BASE', str(Path(__file__).resolve().parents[2])) + '/'
rows = list(csv.DictReader(open(os.environ['BEFUND_CSV'], encoding='utf-8-sig'), delimiter=';'))
IF = json.load(open(B + 'index.json')); IM = json.load(open(B + 'index-m.json'))
ton = {}  # (v, art, k) -> Gründe
def add(v, art, k, g):
    ton.setdefault((v, art, k), []).append(g)
for r in rows:
    v = 'f' if r['Stimme'].startswith('Frau') else 'm'
    art = 'silbe' if r['Art'] == 'Silbentabelle' else 'wort' if r['Art'] == 'Wort' else 'satz'
    b, sic, k = r['Befund'], r['Sicherheit'], r['Schlüssel']
    if art == 'satz':
        continue
    if r['Bereich'] in ('Ton Einsilber', 'Ton Zweisilber'):
        if 'nur statistisch' in b and sic != 'hoch':
            continue
        if sic == 'niedrig' and 'sackt' not in b:
            continue
        add(v, art, k, b.split(' – ')[0][:60])
    elif r['Bereich'] == 'Artefakt' or (r['Bereich'] == 'Tempo' and v == 'f'):
        add(v, art, k, b[:50])
    elif r['Bereich'] == 'Index' and art == 'wort':
        add(v, art, k, b[:50])
add('f', 'wort', '人|ren2', 'alte Fassung fast flach (Bericht 5.1, Frage 6)')
print('Ton/Index:', len(ton), collections.Counter((v, a) for v, a, k in ton))
with open('todo_ton.tsv', 'w') as f:
    for (v, a, k), g in ton.items():
        f.write(f'{v}\t{a}\t{k}\t{"; ".join(g)}\n')
# Brummen (Frau): Bericht + eigene Messung (deutliches Brummen vor der Lösung), ohne Wörter, die neu erzeugt werden
scr = {o['k']: o for o in json.load(open('screen_f_words.json'))}
hum = set()
for r in rows:
    if 'Brummen' in r['Befund'] and r['Stimme'].startswith('Frau') and r['Art'] in ('Wort', 'Silbentabelle'):
        hum.add(('silbe' if r['Art'] == 'Silbentabelle' else 'wort', r['Schlüssel']))
for k, o in scr.items():
    rr = o['r']
    if rr and rr['hum_ms'] >= 14 and rr['hum_db'] > -30:
        hum.add(('wort', k))
hum = {(a, k) for a, k in hum if ('f', a, k) not in ton}
hum = {(a, k) for a, k in hum if (a == 'wort' and k in IF['words'] and 'v' not in IF['words'][k]) or (a == 'silbe' and k in IF['syllables'] and 'w' not in IF['syllables'][k])}
print('Brummen Frau:', len(hum), collections.Counter(a for a, k in hum))
open('todo_hum.tsv', 'w').write(''.join(f'{a}\t{k}\n' for a, k in sorted(hum)))
