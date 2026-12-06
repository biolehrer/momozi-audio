"""Prüfbericht 06.12.2026 in die Datenbank übernehmen: neue Fassungen (Sätze, Brummen, Töne, Ausweichstimmen) eintragen,
alle übrigen Dateien verlustfrei am Ende kürzen (ganze MP3-Rahmen, Stille hinten ~100 ms), Wortzeiten t an die
MP3-Verzögerung anpassen (+46 ms), Dauer d neu, veraltet.json pflegen.

  python build_befund.py --repo ../momozi-audio --sent out_sent --hum out_hum --ton out_ton \
      --version 2026-12-06.5 --version-m 2026-12-06.3
"""
import argparse, collections, datetime, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import mp3trim, post
from lib import decode, SR

KEEP_DAYS = 30
SHIFT_MS = round(post.DELAY * 1000 / SR)  # 46 ms: MP3 ohne LAME-Kopf beginnt 1.105 Samples später
VOICE = {'model': 'Kokoro v1.1-zh', 'license': 'Apache 2.0', 'url': 'https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh'}


def jl(d, pat):
    return [json.loads(l) for f in sorted(Path(d).glob(pat)) for l in open(f, encoding='utf8') if l.strip()]


def stem_of(f):
    import re
    return re.sub(r'\.[0-9a-f]{8}$', '', Path(f).stem)


class Writer:
    def __init__(self, repo):
        self.repo = Path(repo); self.stale = {}; self.written = 0

    def put(self, b, folder, stem, old=None):
        f = f'{folder}/{stem}.{hashlib.sha1(b).hexdigest()[:8]}.mp3'
        p = self.repo / f
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b); self.written += 1
        if old and old != f:
            self.stale[old] = True
        return f


def shift_t(t, y):
    """Wortzeiten der alten Dateien: +46 ms, letztes Ende höchstens hörbares Ende +30 ms"""
    if not t:
        return t
    ae = post.audible_end(y) * 1000 // SR
    out = [[a + SHIFT_MS, b + SHIFT_MS] for a, b in t]
    out[-1][1] = max(out[-1][0] + 50, min(out[-1][1], ae + 30))
    return out


def trim_entry(W, e, folder=None, is_sentence=False):
    """e: Indexeintrag mit f (und t); kürzt die Datei verlustfrei und setzt f, d (und t) neu"""
    src = W.repo / e['f']
    b = src.read_bytes()
    nb, n0, n1 = mp3trim.trim(b, 0.1)
    y = decode(nb)
    e['f'] = W.put(nb, folder or str(Path(e['f']).parent), stem_of(e['f']), e['f'])
    e['d'] = len(y) * 1000 // SR
    if is_sentence and 't' in e:
        e['t'] = shift_t(e['t'], y)
    return n0 - n1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True); ap.add_argument('--sent'); ap.add_argument('--hum'); ap.add_argument('--ton')
    ap.add_argument('--version', required=True); ap.add_argument('--version-m', required=True)
    ap.add_argument('--nur-neu', action='store_true', help='nur neue Fassungen eintragen, nichts kürzen (Nachträge)')
    a = ap.parse_args()
    repo = Path(a.repo); W = Writer(repo)
    IX = {'f': json.loads((repo / 'index.json').read_text(encoding='utf8')),
          'm': json.loads((repo / 'index-m.json').read_text(encoding='utf8'))}
    main_voice = {'f': 'zf_001', 'm': 'zm_013'}
    done = set()  # (v, Bereich, Schlüssel): schon neu, nicht mehr kürzen
    stat = collections.Counter()

    # 1. Sätze
    for r in jl(a.sent, 'sent.*.jsonl') if a.sent else []:
        if not r.get('neu'):
            continue
        e = IX[r['v']]['sentences'].get(r['id'])
        if not e or e['p'] != r['p']:
            print('Satz übersprungen (Text geändert?)', r['id'], file=sys.stderr); continue
        b = (Path(a.sent) / 'mp3' / Path(r['neu']).name).read_bytes() if not Path(r['neu']).is_absolute() else Path(r['neu']).read_bytes()
        e['f'] = W.put(b, str(Path(e['f']).parent), stem_of(e['f']), e['f']); e['d'] = r['d']; e['t'] = r['t']
        done.add((r['v'], 'sentences', r['id'])); stat['satz_' + r['v']] += 1

    # 2. Wörter/Silben: Brummen (Frau), danach Töne (gewinnen, sie schneiden das Brummen selbst)
    def word_entry(v, art, k, b, d, stimme=None, q=None):
        sec = 'syllables' if art == 'silbe' else 'words'
        ix = IX[v][sec]; old = ix.get(k)
        if sec == 'words':
            if old:
                folder, stem = str(Path(old['f']).parent), stem_of(old['f'])
            else:  # Männerwort, das bisher fehlte: Ordner und Name wie bei der Frauenstimme
                ff = IX['f']['words'][k]['f']; folder = str(Path(ff).parent).replace('/w', '/m'); stem = stem_of(ff)
        else:
            folder = 'pinyin' if v == 'f' else 'pinyin-m'; stem = k
        e = {'f': W.put(b, folder, stem, old['f'] if old and 'w' not in old else None), 'd': d}
        if q:
            e['q'] = q
        if stimme and stimme != main_voice[v]:
            e['v'] = stimme
        ix[k] = e; done.add((v, sec, k))

    for r in jl(a.hum, 'hum.*.jsonl') if a.hum else []:
        if not r.get('neu'):
            continue
        old = IX['f']['syllables' if r['art'] == 'silbe' else 'words'].get(r['k'], {})
        word_entry('f', r['art'], r['k'], (Path(a.hum) / 'mp3' / r['neu']).read_bytes(), r['d'], old.get('v'), old.get('q'))
        stat['brummen_' + r['art']] += 1
    for r in jl(a.ton, 'ton.*.jsonl') if a.ton else []:
        if not r.get('neu'):
            continue
        q = 'ton' if r.get('fassung', '').split('/')[3:4] == ['ton'] else None
        word_entry(r['v'], r['art'], r['k'], (Path(a.ton) / 'mp3' / r['neu']).read_bytes(), r['d'], r.get('stimme'), q)
        stat[f"ton_{r['v']}_{r['art']}"] += 1

    # 3. alle übrigen Dateien kürzen
    saved = 0
    for v in ('f', 'm'):
        ix = IX[v]
        for sec in (() if a.nur_neu else ('words', 'sentences', 'syllables')):
            for k, e in ix.get(sec, {}).items():
                if (v, sec, k) in done or 'w' in e:
                    continue
                saved += trim_entry(W, e, is_sentence=(sec == 'sentences')); stat[f'gekuerzt_{v}_{sec}'] += 1
        if 'sample' in ix and not a.nur_neu:
            trim_entry(W, ix['sample'])
        # Silbentabelle: Verweise auf Einsilber folgen der (neuen) Wortdatei
        for k, e in ix.get('syllables', {}).items():
            if 'w' in e:
                w = ix['words'][e['w']]; e['f'], e['d'] = w['f'], w['d']

    # 4. Stimmen, Versionen, veraltet.json
    for v in ('f', 'm'):
        ix = IX[v]
        used = {e['v'] for sec in ('words', 'sentences', 'syllables') for e in ix.get(sec, {}).values() if 'v' in e}
        if v == 'f':
            used.discard(None)
        ix['voices'] = {x: {'name': x, **VOICE} for x in sorted(used)}
        ix['version'] = a.version if v == 'f' else a.version_m
    IX['f'].setdefault('variants', {}).setdefault('m', {})['version'] = a.version_m
    today = datetime.date.today().isoformat(); sp = repo / 'veraltet.json'
    stale = json.loads(sp.read_text(encoding='utf8')) if sp.exists() else {}
    live = {e['f'] for ix in IX.values() for sec in ('words', 'sentences', 'syllables') for e in ix.get(sec, {}).values()}
    live |= {ix['sample']['f'] for ix in IX.values() if 'sample' in ix}
    for f in W.stale:
        if f not in live:
            stale.setdefault(f, today)
    limit = (datetime.date.today() - datetime.timedelta(days=KEEP_DAYS)).isoformat()
    for f, since in list(stale.items()):
        if f in live:
            del stale[f]
        elif since < limit:
            if (repo / f).exists():
                (repo / f).unlink()
            del stale[f]
    sp.write_text(json.dumps(stale, ensure_ascii=False, indent=0, sort_keys=True), encoding='utf8')
    for v, name in (('f', 'index.json'), ('m', 'index-m.json')):
        (repo / name).write_text(json.dumps(IX[v], ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    print(dict(stat), f'neu geschrieben: {W.written}, gekürzt um {saved / SR / 60:.1f} min Stille', file=sys.stderr)


if __name__ == '__main__':
    main()
