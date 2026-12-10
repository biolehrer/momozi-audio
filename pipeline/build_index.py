"""Erzeugte Dateien ins Repo momozi-audio übernehmen und index.json schreiben (Format: formate-app.md Teil B).

  .venv/bin/python build_index.py --out out --repo ../momozi-audio [--version 2026-11-28.1]
Wörter: out/words*.jsonl -> <repo>/hsk<n>/w/<datei>.mp3 (Zusatzwörter: extra/w/)
Sätze:  out/sentences.jsonl (von build_sentences.py) -> <repo>/hsk<n>/s/<id>.mp3
Bestehende Einträge im Index bleiben erhalten, wenn sie nicht neu erzeugt wurden.
"""
import argparse, datetime, hashlib, json, shutil
from pathlib import Path
import ki_aussprache as K

def hashed(src, stem):
    """Dateiname mit kurzem Inhalts-Hash: Die App speichert MP3s dauerhaft (CacheFirst) und erwartet, dass sich der Name ändert,
    sobald sich der Inhalt ändert."""
    import re
    stem = re.sub(r'\.[0-9a-f]{8}$', '', stem)  # alten Hash nicht doppeln
    return f'{stem}.{hashlib.sha1(src.read_bytes()).hexdigest()[:8]}.mp3'


KEEP_DAYS = 30

VOICE = {'model': 'Kokoro v1.1-zh', 'license': 'Apache 2.0', 'url': f'https://huggingface.co/{K.REPO_ID}'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='out'); ap.add_argument('--repo', default='../momozi-audio')
    ap.add_argument('--voice', default='zf_001'); ap.add_argument('--version', default=datetime.date.today().isoformat() + '.1')
    a = ap.parse_args(); out, repo = Path(a.out), Path(a.repo)
    ip = repo / 'index.json'
    idx = json.loads(ip.read_text(encoding='utf8')) if ip.exists() else {'words': {}, 'sentences': {}}
    old_idx = dict(idx); used = set()
    # Ersetzte Dateien bleiben KEEP_DAYS liegen: Geräte mit älterem Index (die App lädt ihn nur beim Start, bei langsamem Netz
    # nimmt sie den gespeicherten) spielen so weiter ab. veraltet.json merkt sich, seit wann eine Datei ersetzt ist.
    today = datetime.date.today().isoformat(); sp_ = repo / 'veraltet.json'
    stale = json.loads(sp_.read_text(encoding='utf8')) if sp_.exists() else {}
    for p in sorted(out.glob('words*.jsonl')):
        for l in open(p, encoding='utf8'):
            w = json.loads(l)
            if 'f' not in w:
                continue
            src = out / w['f']; lvl, name = src.parent.name, src.name
            f = f'{lvl}/w/{hashed(src, src.stem)}'
            (repo / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, repo / f)
            old = idx['words'].get(w['k'].lower(), {}).get('f')
            if old and old != f: stale.setdefault(old, today)
            e = {'f': f, 'd': w['d']}
            if w['v'] != a.voice:
                e['v'] = w['v']; used.add(w['v'])
            idx['words'][w['k'].lower()] = e
    sp = out / 'sentences.jsonl'
    if sp.exists():
        for l in open(sp, encoding='utf8'):
            s = json.loads(l); lvl = s['id'].split('-')[0].replace('h', 'hsk')
            f = f'{lvl}/s/{hashed(out / s["f"], s["id"])}'
            (repo / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(out / s['f'], repo / f)
            old = idx['sentences'].get(s['id'], {}).get('f')
            if old and old != f: stale.setdefault(old, today)
            idx['sentences'][s['id']] = {'f': f, 'p': s['p'], 'd': s['d'], 't': s['t'], **({'v': s['v']} if s.get('v') else {})}
    # Silbentabelle (Pinyin-Bereich): eigene Dateien aus build_silben.py, sonst Verweis auf den passenden Einsilber
    syl = idx.get('syllables', {})
    sp2 = out / 'syllables.jsonl'
    if sp2.exists():
        for l in open(sp2, encoding='utf8'):
            s = json.loads(l)
            if 'f' not in s:
                continue
            f = f'pinyin/{hashed(out / s["f"], Path(s["f"]).stem)}'
            (repo / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(out / s['f'], repo / f)
            old = syl.get(s['k'], {}).get('f')
            if old and old != f and 'w' not in syl[s['k']]: stale.setdefault(old, today)
            syl[s['k']] = {'f': f, 'd': s['d'], **({'q': s['q']} if 'q' in s else {})}
    lst = repo / 'pipeline' / 'silben-tabelle.txt'
    if lst.exists():
        from build_silben import existing
        have = existing(idx['words'])
        for s_ in (l.strip() for l in open(lst, encoding='utf8')):
            for t in '1234':
                k = f'{s_}{t}'
                if not s_ or s_.startswith('#'):
                    continue
                if k in syl:  # eigene Aufnahme oder gewähltes Quellwort behalten, nur dessen Datei auffrischen
                    src = syl[k].get('w')
                    if src in idx['words']:
                        syl[k] = {**syl[k], 'f': idx['words'][src]['f'], 'd': idx['words'][src]['d']}
                elif k in have:
                    w = idx['words'][have[k]]; syl[k] = {'f': w['f'], 'd': w['d'], 'w': have[k]}
    used |= {e['v'] for e in idx['words'].values() if 'v' in e}
    used |= {e['v'] for e in idx['sentences'].values() if 'v' in e}
    idx = {'version': a.version, 'voice': {'name': a.voice, **VOICE}, 'voices': {v: {'name': v, **VOICE} for v in sorted(used)},
           'words': dict(sorted(idx['words'].items())), 'sentences': dict(sorted(idx['sentences'].items()))}
    if syl:
        idx['syllables'] = dict(sorted(syl.items()))
    for k_ in ('variants', 'sample'):  # Verweis auf index-m.json (build_index_m.py) und Stimmprobe (set_sample.py) behalten
        if k_ in old_idx: idx[k_] = old_idx[k_]
    live = {e['f'] for e in idx['words'].values()} | {e['f'] for e in idx['sentences'].values()} | {e['f'] for e in syl.values()}
    limit = (datetime.date.today() - datetime.timedelta(days=KEEP_DAYS)).isoformat()
    for f, since in list(stale.items()):
        if f in live: del stale[f]
        elif since < limit:
            if (repo / f).exists(): (repo / f).unlink()
            del stale[f]
    sp_.write_text(json.dumps(stale, ensure_ascii=False, indent=0, sort_keys=True), encoding='utf8')
    ip.write_text(json.dumps(idx, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    print(f"{len(idx['words'])} Wörter, {len(idx['sentences'])} Sätze, Ausweichstimmen: {sorted(used)}")


if __name__ == '__main__':
    main()
