"""Ergebnisse von build_ton.py / build_mehrsilber.py (ton.*.jsonl, ms.*.jsonl) in einen Teil-Index übernehmen (z. B. index-m.json).

  .venv/bin/python ueber_m.py --out out_m_ton --repo stage_m --index index-m.json
Nur Einträge mit neuer Fassung; Datei bekommt neuen Inhalts-Hash im selben Ordner.
"""
import argparse, json, shutil
from pathlib import Path
from build_index import hashed

ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--repo'); ap.add_argument('--index', default='index-m.json'); ap.add_argument('--ohne', default='', help='Schlüssel (Komma) oder JSON-Datei mit Liste, die nicht übernommen werden')
a = ap.parse_args()
ohne = set(json.load(open(a.ohne, encoding='utf8'))) if a.ohne.endswith('.json') else set(filter(None, a.ohne.split(',')))
out, repo = Path(a.out), Path(a.repo)
ip = repo / a.index; idx = json.loads(ip.read_text(encoding='utf8')); n = 0
import datetime; sp_ = repo / 'veraltet.json'; stale = json.loads(sp_.read_text(encoding='utf8')) if sp_.exists() else {}
today = datetime.date.today().isoformat()
for p in sorted(list(out.glob('ton.*.jsonl')) + list(out.glob('ms.*.jsonl'))):
    for l in open(p, encoding='utf8'):
        r = json.loads(l)
        if not r.get('fassung') or r['k'].lower() in ohne:
            continue
        k = r['k'].lower(); src = out / r['f']; f = f"{Path(r['f']).parent}/{hashed(src, Path(r['f']).stem)}"
        shutil.copyfile(src, repo / f)
        o = idx['words'].get(k, {}).get('f')
        if o and o != f and (repo / o).exists(): stale.setdefault(o, today)
        idx['words'][k] = {**idx['words'].get(k, {}), 'f': f, 'd': r['d']}; n += 1  # fehlte k (unsicher), ist es jetzt sicher gehört
ip.write_text(json.dumps(idx, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
sp_.write_text(json.dumps(stale, ensure_ascii=False, indent=0, sort_keys=True), encoding='utf8')
print(f'{n} Fassungen übernommen aus {out}')
