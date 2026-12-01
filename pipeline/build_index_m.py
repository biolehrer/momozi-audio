"""Männerstimme für Wörter in ein eigenes Teil-Index übernehmen (die App lädt es nur, wenn die Männerstimme gewählt ist).

  .venv/bin/python build_index_m.py --out out_m --repo ../momozi-audio
Wörter: out_m/words*.jsonl -> <repo>/hsk<n>/m/<datei>.mp3, Index: <repo>/index-m.json
Format wie der Abschnitt words in index.json: {"<wort>|<pinyin>": {"f", "d", optional "v"}}.
Fehlt ein Wort in index-m.json (auch: von SenseVoice nicht sicher erkannt, ok=false), spielt die App die Hauptstimme.
In index.json verweist variants.m auf dieses Teil-Index.
"""
import argparse, datetime, json, shutil
from pathlib import Path
from build_index import hashed, VOICE, KEEP_DAYS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='out_m'); ap.add_argument('--repo', default='../momozi-audio')
    ap.add_argument('--voice', default='zm_013'); ap.add_argument('--version', default=datetime.date.today().isoformat() + '.1')
    a = ap.parse_args(); out, repo = Path(a.out), Path(a.repo)
    ip = repo / 'index-m.json'
    old = json.loads(ip.read_text(encoding='utf8')) if ip.exists() else {'words': {}}
    words = old['words']; used = set()
    today = datetime.date.today().isoformat(); sp_ = repo / 'veraltet.json'
    stale = json.loads(sp_.read_text(encoding='utf8')) if sp_.exists() else {}
    for p in sorted(out.glob('words*.jsonl')):
        for l in open(p, encoding='utf8'):
            w = json.loads(l)
            if 'f' not in w or not w.get('ok', True):  # von der Erkennung nicht sicher verstanden: App nimmt die Hauptstimme
                continue
            src = out / w['f']; lvl = src.parent.name
            f = f'{lvl}/m/{hashed(src, src.stem)}'
            (repo / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, repo / f)
            o = words.get(w['k'].lower(), {}).get('f')
            if o and o != f: stale.setdefault(o, today)
            e = {'f': f, 'd': w['d']}
            if w['v'] != a.voice: e['v'] = w['v']
            words[w['k'].lower()] = e
    used = {e['v'] for e in words.values() if 'v' in e}
    idx = {'version': a.version, 'voice': {'name': a.voice, **VOICE}, 'voices': {v: {'name': v, **VOICE} for v in sorted(used)},
           'words': dict(sorted(words.items())), **({'sample': old['sample']} if 'sample' in old else {})}
    ip.write_text(json.dumps(idx, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    sp_.write_text(json.dumps(stale, ensure_ascii=False, indent=0, sort_keys=True), encoding='utf8')
    # Verweis im Haupt-Index
    mp = repo / 'index.json'; m = json.loads(mp.read_text(encoding='utf8'))
    m['variants'] = {'m': {'index': 'index-m.json', 'voice': a.voice, 'version': a.version, 'scope': 'words'}}
    m['version'] = a.version
    mp.write_text(json.dumps(m, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    print(f'{len(words)} Wörter Männerstimme, Ausweichstimmen: {sorted(used)}')


if __name__ == '__main__':
    main()
