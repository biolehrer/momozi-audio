"""Sätze und Textzeilen in Frau G / Mann B nachliefern, die in der App neu sind oder sich geändert haben.

Neue Inhalte (Lektionen, Texte, Abschlusstest) kommen oft vor ihrem Ton auf main. sammeln.py nahm nur, was schon eine
Aufnahme hatte; was damals noch fehlte, fiel bei der Umstellung auf Qwen durch. Dieses Skript geht von den Inhalten aus.

    python nachtrag.py pruefe  --app <momozi-v2> [--repo <momozi-audio>]
    python nachtrag.py auftrag --app <momozi-v2> [--repo <momozi-audio>] --out auftrag.json
    python produktion.py --auftrag auftrag.json --out <lauf>
    python nachtrag.py einbau  --lauf <lauf> --auftrag auftrag.json [--repo <momozi-audio>] --version JJJJ-MM-TT.N [--auch k@stimme …]

Was eine Aufnahme braucht (so spielt die App): alle Lernsätze (sentences.json); in Gesprächen und Podcasts jede Zeile
mit `who` (Stimme der Rolle) samt `choice.also` (Stimme der Zeile) sowie Fragen und Antworten; in Geschichten nur Fragen
und Antworten, die Zeilen selbst bleiben stumm; im Abschlusstest die Hörzeilen (`lines`, `ask`, `say` der hear*-Teile,
Stimme aus `voice`). Zeilen ohne Sprecher brauchen beide Stimmen: Frau G in index.json, Mann B in index-m.json.
Eine Aufnahme passt nur, wenn ihr `p` genau dem `spoken` entspricht.

`pruefe` listet, was fehlt oder nicht mehr passt (Rückgabe 1, wenn etwas fehlt). `auftrag` schreibt dafür die Liste für
produktion.py (Mehrfachlesungen mit `lesung_pruefen`). `einbau` bereitet jede Aufnahme wie einbau.py auf (Zuschnitt,
Lautstärke, MP3, Gegenhören, Wortzeiten) und trägt sie ein; die alte Datei kommt nach veraltet.json. Übernommen wird nur,
was nach der MP3 sicher erkannt ist (gleich / gleiche Lesung) und Wortzeiten hat; anderes nach eigenem Abhören mit
`--auch k@stimme`. Einträge mit `lesung_pruefen` übernimmt es erst nach `--auch` (Lesung vorher prüfen, z. B. mit dem
Lautmodell wie bei den Mehrfachlesungen).
"""
import argparse, datetime, glob, json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STIMME = {'f': 'frau-g', 'm': 'mann-b'}


def bedarf(app):
    """(id, stimme, Index) -> Inhaltsobjekt für alles, was die App mit eigener Aufnahme spielt."""
    out = {}

    def need(o, st, where):
        out[(o['id'], st, where)] = o

    def both(o):
        need(o, 'frau-g', 'main'); need(o, 'mann-b', 'm')

    def frage(q):  # Fragen und Antworten nach Texten: ohne Sprecher
        if isinstance(q, dict):
            if 'id' in q and 'spoken' in q: both(q)
            for v in q.values(): frage(v)
        elif isinstance(q, list):
            for v in q: frage(v)

    for f in sorted(glob.glob(f'{app}/content/hsk*/*.json')):
        name, data = os.path.basename(f), json.load(open(f, encoding='utf8'))
        if name == 'sentences.json':
            frage(data)
        elif name in ('conversations.json', 'podcasts.json', 'stories.json'):
            for t in data.get(name.split('.')[0], []):
                sp = t.get('speakers', {})
                for l in t.get('lines', []):
                    if l.get('who') and 'spoken' in l:
                        st = STIMME[sp[l['who']]['voice']]
                        need(l, st, 'main')
                        for alt in (l.get('choice') or {}).get('also', []):
                            need(alt, st, 'main')
                frage(t.get('questions', []))
        elif name == 'exam.json':
            for form, sets in data.items():
                if not form.startswith('hear'): continue
                for s in sets:
                    for it in [s.get('example')] + s.get('items', []):
                        for l in (it or {}).get('lines', []) + [(it or {}).get(k) for k in ('ask', 'say')]:
                            if l: need(l, STIMME[l['voice']], 'main')
    return out


def offen(app, repo):
    idx = json.load(open(f'{repo}/index.json', encoding='utf8')); idm = json.load(open(f'{repo}/index-m.json', encoding='utf8'))
    res = []
    for (sid, st, where), o in sorted(bedarf(app).items()):
        e = (idx if where == 'main' else idm)['sentences'].get(sid)
        stimme_ok = e is not None and (e.get('v') == 'mann-b') == (st == 'mann-b' and where == 'main')
        if e is None: grund = 'fehlt'
        elif e['p'] != o['spoken']: grund = 'p alt'
        elif not stimme_ok: grund = 'stimme'
        else: continue
        res.append({'k': sid, 'stimme': st, 'index': where, 'grund': grund, 'zh': o['zh'], 'p': o['spoken']})
    return res


def lesung_risiko(zh, spoken):
    from pypinyin import lazy_pinyin, Style
    han = re.sub(r'[^一-鿿]', '', zh)
    norm = lambda p: ' '.join(re.sub(r'^er$', 'r', x.replace('ü', 'v').lower()) for x in p.split())
    sp = re.sub(r'[^a-z0-9 ]', ' ', spoken.replace('/', ' ')).split()
    std = lazy_pinyin(han, style=Style.TONE3, neutral_tone_with_five=True, v_to_u=False)
    ohne = lambda xs: norm(' '.join(re.sub(r'[1-5]$', '', x) for x in xs))
    return ohne(sp) != ohne(std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('was', choices=['pruefe', 'auftrag', 'einbau'])
    ap.add_argument('--app'); ap.add_argument('--repo', default=str(HERE.parent.parent))
    ap.add_argument('--out'); ap.add_argument('--lauf'); ap.add_argument('--auftrag'); ap.add_argument('--version')
    ap.add_argument('--auch', nargs='*', default=[], help='k@stimme: nach eigenem Abhören trotzdem übernehmen')
    a = ap.parse_args()

    if a.was in ('pruefe', 'auftrag'):
        res = offen(a.app, a.repo)
        import collections
        c = collections.Counter((r['k'][:2], r['index'], r['stimme'], r['grund']) for r in res)
        for k in sorted(c): print(*k, c[k])
        print(len(res), 'Aufnahmen fehlen oder passen nicht')
        if a.was == 'pruefe':
            for r in res: print(r['k'], r['stimme'], r['grund'], r['zh'])
            sys.exit(1 if res else 0)
        jobs, seen = [], set()
        for r in res:
            if (r['k'], r['stimme']) in seen: continue
            seen.add((r['k'], r['stimme']))
            m = re.match(r'h(\d)-', r['k'])
            jobs.append({'k': r['k'], 'typ': 's', 'stimme': r['stimme'], 'zh': r['zh'], 'p': r['p'], 'stufe': int(m.group(1)) if m else 7,
                         'index': r['index'], **({'lesung_pruefen': True} if lesung_risiko(r['zh'], r['p']) else {})})
        json.dump(jobs, open(a.out, 'w', encoding='utf8'), ensure_ascii=False, indent=0)
        print(len(jobs), 'Aufträge →', a.out)
        return

    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
    import einbau
    repo = Path(a.repo)
    auftrag = {(j['k'], j['stimme']): j for j in json.load(open(a.auftrag, encoding='utf8'))}
    auch = set(a.auch)
    idx = json.loads((repo / 'index.json').read_text(encoding='utf8'))
    idm = json.loads((repo / 'index-m.json').read_text(encoding='utf8'))
    sp = repo / 'veraltet.json'
    stale = json.loads(sp.read_text(encoding='utf8')) if sp.exists() else {}
    today = datetime.date.today().isoformat()
    neu, liegen = [], []
    for l in open(f'{a.lauf}/ergebnis.jsonl', encoding='utf8'):
        e = json.loads(l)
        j = auftrag.get((e['k'], e['stimme']))
        if not j or 'f' not in e: continue
        r = einbau._bearbeite(f"{a.lauf}/{e['f']}", j)
        frei = f"{e['k']}@{e['stimme']}" in auch
        sicher = r['cls'] in ('gleich', 'gleiche_lesung') and not j.get('lesung_pruefen')
        if not r.get('t') or not (sicher or frei):
            liegen.append((e['k'], e['stimme'], r['cls'], r['asr'], 'lesung_pruefen' if j.get('lesung_pruefen') else '')); continue
        where = j.get('index', 'main' if j['stimme'] == 'frau-g' else 'm')
        sec = (idx if where == 'main' else idm)['sentences']
        ordner = f"hsk{j['stufe']}/{'s' if where == 'main' else 'sm'}" if j['stufe'] <= 6 else ('extra/s' if where == 'main' else 'extra/sm')
        p = repo / ordner / f"{e['k']}.tmp"
        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(r['mp3'])
        f = f"{ordner}/{einbau.hashed(p, e['k'])}"; p.rename(repo / f)
        alt = sec.get(e['k'])
        if alt and alt['f'] != f: stale.setdefault(alt['f'], today)
        sec[e['k']] = {'f': f, 'p': j['p'], 'd': r['d'], 't': r['t'], **({'v': 'mann-b'} if where == 'main' and j['stimme'] == 'mann-b' else {})}
        neu.append((e['k'], e['stimme']))
    if 'mann-b' not in idx.get('voices', {}) and any(e.get('v') == 'mann-b' for e in idx['sentences'].values()):
        idx.setdefault('voices', {})['mann-b'] = {'name': 'mann-b', **einbau.QWEN}
    idx['sentences'] = dict(sorted(idx['sentences'].items())); idm['sentences'] = dict(sorted(idm['sentences'].items()))
    idx['version'] = idm['version'] = idx['variants']['m']['version'] = a.version
    sp.write_text(json.dumps(stale, ensure_ascii=False, indent=0, sort_keys=True), encoding='utf8')
    (repo / 'index.json').write_text(json.dumps(idx, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    (repo / 'index-m.json').write_text(json.dumps(idm, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    print(len(neu), 'eingetragen;', len(liegen), 'liegen zum Abhören:')
    for x in liegen: print(' ', *x)


if __name__ == '__main__':
    main()
