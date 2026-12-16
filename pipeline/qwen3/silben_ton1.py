"""Silbentabelle: Silben im 1. Ton ohne Aufnahme in der Hauptstimme nachtragen (16.12.2026).

    python silben_ton1.py --repo <momozi-audio> --liste <auswahl.jsonl> --version 2026-12-16.5

auswahl.jsonl: je Zeile {"k": "ma1", "stimme": "frau-g"|"mann-b", "f": <wav 24 kHz>, "q": "ton"|"silbe", "quelle": "qwen"|"cosyvoice"}.
Qwen spricht ein seltenes Zeichen gleicher Lesung; wo es keins gibt, CosyVoice 3 mit Pinyin-Eingabe und derselben
Stimmvorlage. Aufbereitung wie einbau.py (Zuschnitt, Lautstärke, MP3). Ersetzt wird nur `syllables[k]` in index.json
(Frau G) bzw. index-m.json (Mann B), und nur dort, wo bisher keine Aufnahme der Hauptstimme stand (fehlend oder `v`).
Wörter, Sätze und alle übrigen Silben bleiben unverändert. Die alte Datei kommt nach veraltet.json.
"""
import argparse, datetime, json, re, sys
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import einbau  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True); ap.add_argument('--liste', required=True); ap.add_argument('--version', required=True)
a = ap.parse_args(); repo = Path(a.repo)
today = datetime.date.today().isoformat()
sp = repo / 'veraltet.json'
stale = json.loads(sp.read_text(encoding='utf8')) if sp.exists() else {}
dateien = {'frau-g': ('index.json', 'pinyin'), 'mann-b': ('index-m.json', 'pinyin-m')}
idx = {st: json.loads((repo / fn).read_text(encoding='utf8')) for st, (fn, _) in dateien.items()}
stamm = lambda f: re.sub(r'\.[0-9a-f]{8}$', '', Path(f).stem)
n = {'frau-g': 0, 'mann-b': 0}
for l in open(a.liste, encoding='utf8'):
    r = json.loads(l); k, st = r['k'], r['stimme']; syl = idx[st]['syllables']
    alt = syl.get(k)
    if alt and not alt.get('v'):
        continue  # schon in der Hauptstimme
    x, sr = sf.read(r['f'], dtype='float32')
    assert sr == einbau.SAMPLE_RATE, (r['f'], sr)
    y = einbau.tidy(einbau.zuschnitt(x, sr)); mp3 = einbau.to_mp3(y)
    ordner = dateien[st][1]; stem = stamm(alt['f']) if alt and 'w' not in alt else k
    p = repo / ordner / f'{stem}.tmp'; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(mp3)
    f = f'{ordner}/{einbau.hashed(p, stem)}'; p.rename(repo / f)
    if alt and 'w' not in alt and alt['f'] != f:
        stale.setdefault(alt['f'], today)
    syl[k] = {'f': f, 'd': int(round(len(y) / sr * 1000)), 'q': r['q']}
    n[st] += 1
for st, (fn, _) in dateien.items():
    i = idx[st]; i['version'] = a.version
    if 'variants' in i: i['variants']['m']['version'] = a.version
    (repo / fn).write_text(json.dumps(i, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
sp.write_text(json.dumps(stale, ensure_ascii=False, indent=0, sort_keys=True), encoding='utf8')
print('neu', n)
