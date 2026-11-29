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
    return f'{stem}.{hashlib.sha1(src.read_bytes()).hexdigest()[:8]}.mp3'


VOICE = {'model': 'Kokoro v1.1-zh', 'license': 'Apache 2.0', 'url': f'https://huggingface.co/{K.REPO_ID}'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='out'); ap.add_argument('--repo', default='../momozi-audio')
    ap.add_argument('--voice', default='zf_001'); ap.add_argument('--version', default=datetime.date.today().isoformat() + '.1')
    a = ap.parse_args(); out, repo = Path(a.out), Path(a.repo)
    ip = repo / 'index.json'
    idx = json.loads(ip.read_text(encoding='utf8')) if ip.exists() else {'words': {}, 'sentences': {}}
    used = set()
    for p in sorted(out.glob('words*.jsonl')):
        for l in open(p, encoding='utf8'):
            w = json.loads(l)
            if 'f' not in w:
                continue
            src = out / w['f']; lvl, name = src.parent.name, src.name
            f = f'{lvl}/w/{hashed(src, src.stem)}'
            (repo / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, repo / f)
            old = idx['words'].get(w['k'].lower(), {}).get('f')
            if old and old != f and (repo / old).exists(): (repo / old).unlink()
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
            if old and old != f and (repo / old).exists(): (repo / old).unlink()
            idx['sentences'][s['id']] = {'f': f, 'p': s['p'], 'd': s['d'], 't': s['t']}
    used |= {e['v'] for e in idx['words'].values() if 'v' in e}
    idx = {'version': a.version, 'voice': {'name': a.voice, **VOICE}, 'voices': {v: {'name': v, **VOICE} for v in sorted(used)},
           'words': dict(sorted(idx['words'].items())), 'sentences': dict(sorted(idx['sentences'].items()))}
    ip.write_text(json.dumps(idx, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    print(f"{len(idx['words'])} Wörter, {len(idx['sentences'])} Sätze, Ausweichstimmen: {sorted(used)}")


if __name__ == '__main__':
    main()
