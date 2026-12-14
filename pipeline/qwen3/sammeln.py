"""Auftragsliste für die Qwen3-Produktion: alle Wörter und Sätze, die heute eine Aufnahme haben, je Stimme."""
import json, re, sys, glob, subprocess
from pypinyin import lazy_pinyin, Style
A, V = (sys.argv[1:3] + ['/home/user/momozi-audio', '/home/user/momozi-v2'][len(sys.argv[1:3]):])  # momozi-audio, momozi-v2
git = lambda f: json.loads(subprocess.check_output(['git', '-C', A, 'show', f'origin/main:{f}']))
idx, idm = git('index.json'), git('index-m.json')
lv = json.load(open(f'{A}/pipeline/hsk_levels.json')); lv.update({k: 7 for k in json.load(open(f'{A}/pipeline/extra_levels.json'))} if isinstance(json.load(open(f'{A}/pipeline/extra_levels.json')), dict) else {})
content = {}
def walk(o):
    if isinstance(o, dict):
        if 'id' in o and 'zh' in o and 'spoken' in o: content.setdefault(o['id'], o)
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
for f in sorted(glob.glob(f'{V}/content/hsk*/*.json')): walk(json.load(open(f)))
han = lambda s: re.sub(r'[^一-鿿]', '', s)
def norm(p): return ' '.join(re.sub(r'^er(\d?)$', r'r\1', x.replace('ü', 'v').lower()) for x in p.split())
def default_reading(zh):
    return norm(' '.join(lazy_pinyin(zh, style=Style.TONE3, neutral_tone_with_five=True, v_to_u=False)))
def same_reading(zh, py):
    want, got, cs = norm(py).split(), default_reading(zh).split(), han(zh)
    if len(want) != len(got): return False
    for i, (w, g, c) in enumerate(zip(want, got, cs)):
        bw, bg = re.sub(r'[1-5]$', '', w), re.sub(r'[1-5]$', '', g)
        if {bw, bg} == {'r', 'er'}: continue
        if bw != bg: return False
        tw, tg = w[-1], g[-1]
        if tw == tg or '5' in (tw, tg) or c in '一不': continue
        if tw == '2' and tg == '3' and i + 1 < len(want) and want[i + 1].endswith('3'): continue
        return False
    return True
jobs, alt, fehlt = [], [], []
for key in idx['words']:
    zh, py = key.split('|')
    stufe = lv.get(key, 7)
    if not han(zh) or len(han(zh)) != len(py.split()):
        alt.append({'k': key, 'grund': 'form'}); continue
    if not same_reading(zh, py):
        alt.append({'k': key, 'grund': 'lesung', 'standard': default_reading(zh)}); continue
    for st in ('frau-g', 'mann-b'):
        jobs.append({'k': key, 'typ': 'w', 'stimme': st, 'zh': zh, 'n': py, 'stufe': stufe})
def satz(sid, st):
    o = content.get(sid)
    if not o: fehlt.append(sid); return
    m = re.match(r'h(\d)-', sid); stufe = int(m.group(1)) if m else 7
    sp = re.sub(r'[^a-z0-9 ]', ' ', o['spoken'].replace('/', ' ')).split()
    risk = norm(' '.join(re.sub(r'[1-5]$', '', x) for x in sp)) != norm(' '.join(re.sub(r'[1-5]$', '', x) for x in default_reading(han(o['zh'])).split()))
    jobs.append({'k': sid, 'typ': 's', 'stimme': st, 'zh': o['zh'], 'p': o['spoken'], 'stufe': stufe, **({'lesung_pruefen': True} if risk else {})})
for sid, e in idx['sentences'].items(): satz(sid, 'mann-b' if e.get('v', '').startswith('zm') else 'frau-g')
for sid in idm.get('sentences', {}): satz(sid, 'mann-b')
seen = set(); out = []
for j in jobs:
    if (j['k'], j['stimme']) in seen: continue
    seen.add((j['k'], j['stimme'])); out.append(j)
# Reihenfolge: Stufe für Stufe, darin erst Wörter, dann Sätze; HSK 4–6 und Zusatz zuletzt
out.sort(key=lambda j: (min(j['stufe'], 4), j['typ'] != 'w', j['stimme'], j['stufe']))
json.dump(out, open(f'{A}/pipeline/qwen3/auftrag.json', 'w'), ensure_ascii=False, indent=0)
json.dump({'alt': alt, 'ohne_inhalt': fehlt}, open(f'{A}/pipeline/qwen3/bleibt_alt.json', 'w'), ensure_ascii=False, indent=0)
import collections
c = collections.Counter((min(j['stufe'], 4), j['typ'], j['stimme']) for j in out)
for k in sorted(c): print(k, c[k])
print('jobs', len(out), 'woerter alt', len(alt), collections.Counter(a['grund'] for a in alt), 'ohne inhalt', len(fehlt), 'lesung_pruefen', sum('lesung_pruefen' in j for j in out))
print('zeichen', sum(len(j['zh']) for j in out))
