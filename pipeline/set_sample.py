"""Stimmprobe für den Umschalter in den Optionen: ein kurzer Satz je Stimme als Feld `sample` in index.json bzw. index-m.json.

  .venv/bin/python set_sample.py --src out_probe_f --repo ../momozi-audio --index index.json --dir extra/s --version 2026-12-01.2
  .venv/bin/python set_sample.py --src out_probe_m --repo ../momozi-audio --index index-m.json --dir extra/m --version 2026-12-01.2
Quelle: sentences.jsonl von build_sentences.py mit genau einem Satz (zh steht in --zh).
"""
import argparse, json, shutil
from pathlib import Path
from build_index import hashed

ap = argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--repo'); ap.add_argument('--index'); ap.add_argument('--dir')
ap.add_argument('--version'); ap.add_argument('--zh', default='你好！我会说中文，你呢？'); a = ap.parse_args()
src, repo = Path(a.src), Path(a.repo)
s = json.loads(open(src / 'sentences.jsonl', encoding='utf8').readline())
f = f'{a.dir}/{hashed(src / s["f"], "stimmprobe")}'
(repo / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src / s['f'], repo / f)
ip = repo / a.index; idx = json.loads(ip.read_text(encoding='utf8'))
idx['sample'] = {'zh': a.zh, 'p': s['p'], 'f': f, 'd': s['d']}; idx['version'] = a.version
ip.write_text(json.dumps(idx, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
if a.index != 'index.json':  # Version des Teil-Index auch im Verweis
    mp = repo / 'index.json'; m = json.loads(mp.read_text(encoding='utf8'))
    for v in m.get('variants', {}).values():
        if v['index'] == a.index: v['version'] = a.version
    m['version'] = a.version
    mp.write_text(json.dumps(m, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
print(a.index, idx['sample'])
