"""Einzelne Aufnahmen ersetzen, ohne den ganzen Bestand neu aufzubereiten (wie einbau.py, nur für eine Liste).

    python ersetze.py --repo <momozi-audio> --liste <auswahl.jsonl> --version 2026-12-16.1

auswahl.jsonl: je Zeile {"k", "wav"[, "stimme"]} – Schlüssel wie in auftrag.json (Wort „zh|pinyin“ oder Satz-ID),
Stimme Mann B, wenn nicht angegeben. Jede Aufnahme läuft durch einbau._bearbeite (Zuschnitt, Lautstärke, MP3,
Gegenhören, Wortzeiten). Mann B: Lernsätze und Wörter in index-m.json (samt Silben, die auf das Wort zeigen) und
Männerzeilen der Gespräche und Podcasts in index.json. Frau G: Wörter, Silben und Sätze ohne `v` in index.json.
Die alte Datei kommt nach veraltet.json. Die Version beider Indizes wird gesetzt.
"""
import argparse, datetime, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import einbau  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True); ap.add_argument('--liste', required=True); ap.add_argument('--version', required=True)
ap.add_argument('--auftrag-zusatz', nargs='*', default=[], help='weitere Auftragsdateien (z. B. aus nachtrag.py) für Sätze, die nicht in auftrag.json stehen')
a = ap.parse_args(); repo = Path(a.repo)
auftrag = {(j['k'], j['stimme']): j for f in [HERE / 'auftrag.json', *a.auftrag_zusatz] for j in json.load(open(f, encoding='utf8'))}
idx = json.loads((repo / 'index.json').read_text(encoding='utf8'))
idm = json.loads((repo / 'index-m.json').read_text(encoding='utf8'))
sp = repo / 'veraltet.json'
stale = json.loads(sp.read_text(encoding='utf8')) if sp.exists() else {}
today = datetime.date.today().isoformat()
stamm = lambda f: re.sub(r'\.[0-9a-f]{8}$', '', Path(f).stem)


def ablegen(mp3, alt_f):
    ordner = str(Path(alt_f).parent); p = repo / ordner / f'{stamm(alt_f)}.tmp'
    p.write_bytes(mp3)
    f = f'{ordner}/{einbau.hashed(p, stamm(alt_f))}'; p.rename(repo / f)
    if f != alt_f: stale.setdefault(alt_f, today)
    return f


ersetzt, fehler = [], []
for l in open(a.liste, encoding='utf8'):
    e = json.loads(l); st = e.get('stimme', 'mann-b')
    # Wörter, die nachträglich dazukamen (Mehrfachlesungen), stehen nicht im Auftrag: wie in einbau.main aus dem Schlüssel
    j = auftrag.get((e['k'], st)) or {'k': e['k'], 'stimme': st, 'typ': 'w', 'zh': e['k'].split('|')[0], 'n': e['k'].split('|')[1]}
    r = einbau._bearbeite(e['wav'], j)
    ix = idm if st == 'mann-b' else idx
    if r['cls'] not in ('gleich', 'gleiche_lesung') or (j['typ'] == 's' and not r.get('t')):
        fehler.append((e['k'], r['cls'], r['asr'])); continue
    if j['typ'] == 'w':
        alt = ix['words'][e['k']]
        ix['words'][e['k']] = {'f': ablegen(r['mp3'], alt['f']), 'd': r['d']}
        for s in ix.get('syllables', {}).values():
            if s.get('w') == e['k']:
                s.update({'f': ix['words'][e['k']]['f'], 'd': r['d']}); s.pop('v', None)
    else:
        for d_ in ((idm['sentences'], idx['sentences']) if st == 'mann-b' else (idx['sentences'],)):
            alt = d_.get(e['k'])
            if alt and (d_ is idm['sentences'] or alt.get('v') == st or (st == 'frau-g' and not alt.get('v'))):
                d_[e['k']] = {**alt, 'f': ablegen(r['mp3'], alt['f']), 'p': j['p'], 'd': r['d'], 't': r['t']}
    ersetzt.append(e['k'])

idx['version'] = idm['version'] = a.version
idx['variants']['m']['version'] = a.version
sp.write_text(json.dumps(stale, ensure_ascii=False, indent=0, sort_keys=True), encoding='utf8')
(repo / 'index.json').write_text(json.dumps(idx, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
(repo / 'index-m.json').write_text(json.dumps(idm, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
print(len(ersetzt), 'ersetzt;', len(fehler), 'nicht übernommen:', fehler)
