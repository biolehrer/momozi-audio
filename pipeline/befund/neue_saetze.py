"""Neue Satzdateien gleich im Stand nach dem Prüfbericht (06.12.2026) erzeugen, in einem Durchgang.

  python neue_saetze.py --voice zf_001 --out out_neu saetze.json [--tempi 0.8,0.85,0.9,0.95] [--shard i/n]
  (saetze.json: {"sentences": [{"id", "zh", "spoken"}]}, z. B. aus content/hsk2 der App)

Fassungen in dieser Reihenfolge, die erste genau gehörte gilt, sonst die beste gleich klingende:
1. nur zf_001, Satz beginnt im 3. Ton: Anlauf „我说，“ (Anfangssilbe sonst zu hoch, wie job_sent.py);
2. Komma als Anlauf, dann ohne Anlauf, je Tempo (wie build_sentences.py);
3. Vorsatz „他说，“, am ersten Laut geschnitten (wie nachbau_saetze.py; zm_013 spricht kurze Sätze sonst oft mit falschem Ton),
   bis zu 3 Würfe je Tempo.
Gleich klingende Schreibungen (的/得/地, 他/她) gelten als genau gehört. Was danach nicht stimmt, mit --gruendlich --ids … in einen
eigenen Ordner nachbauen: Komma und vier Vorsätze (我说，他说，他问，你看，) je Tempo mit bis zu 4 Würfen.
Jede Fassung wie job_sent.process_raw: Brummen am Anlaut schneiden (zf_001), Pausen an Satzzeichen (Komma 180 ms,
Satzende 350 ms), Stille am Ende ~100 ms, vorn vor dem ersten Laut höchstens 50 ms (trim_front), einmal kodieren; Wortzeiten in Abspielzeit (+46 ms Kodierverzögerung).
Ergebnis: <out>/sentences/<id>.mp3 und <out>/sentences.jsonl (id, f, p, d, t, ok, v, judge, gehoert, fassung) im Format von
build_sentences.py, damit build_index.py und build_index_m.py --saetze sie übernehmen.
"""
import argparse, json, re, sys, time
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402
from lib import K  # noqa: E402
from job_sent import SV, process_raw, finish, times_ms, first_tone, WOSHUO  # noqa: E402
from build_sentences import judge, SPEEDS, POST_MS  # noqa: E402

TASHUO = K.pinyin_to_phonemes('ta1 shuo1') + ','
TRIES = 3
# Nachbau (--gruendlich): weitere kurze Vorsätze, je Tempo mehrere Würfe
VORSAETZE = {'woshuo': WOSHUO, 'tashuo': TASHUO, 'tawen': K.pinyin_to_phonemes('ta1 wen4') + ',',
             'nikan': K.pinyin_to_phonemes('ni3 kan4') + ','}
NORM = str.maketrans({'得': '的', '地': '的', '她': '他', '它': '他'})
# Den Namen 欣怡 schreibt die Erkennung fast immer gleich klingend anders (心仪, 心怡, 新怡 …). Ohne diese Gleichsetzung
# probierte jeder Satz mit dem Namen alle Fassungen durch (HSK 3: rund 20 Würfe statt einem).
NAMES = {'欣怡': ('心仪', '心怡', '新怡', '新仪', '心移', '欣仪', '心宜', '新宜')}


def same_sound(heard):
    for name, alts in NAMES.items():
        for a in alts:
            heard = heard.replace(a, name)
    return heard.translate(NORM)


def score(heard, zh):
    """judge(), dazu gleich klingende Schreibungen (的/得/地, 他/她, der Name 欣怡) als genau gehört"""
    j = judge(heard, zh)
    return 2 if j < 2 and judge(same_sound(heard), zh.translate(NORM)) == 2 else j


def trim_front(seg, times, keep=0.05):
    """Ohne Anlauf lässt Kokoro vorn oft 300 ms Stille: vor dem ersten Laut auf 50 ms kürzen (wie trim_vorn.py), Wortzeiten mit"""
    f = lib.SR // 100; n = len(seg) // f
    if n == 0:
        return seg, times
    e = np.sqrt(np.mean(seg[: n * f].astype(np.float64).reshape(n, f) ** 2, axis=1)) + 1e-9
    cut = max(0, int(np.argmax(20 * np.log10(e / e.max()) > -40)) * f - int(keep * lib.SR))
    return seg[cut:], [(max(0.0, round(a - cut / lib.SR, 3)), max(0.0, round(b - cut / lib.SR, 3))) for a, b in times]


def plan(voice, p, tempi, gruendlich=False):
    if gruendlich:
        return [(n, pre, sp, 4) for sp in tempi for n, pre in [('komma', None), *VORSAETZE.items()]]
    out = []
    if voice == 'zf_001' and first_tone(p) == 3:
        out += [('woshuo', WOSHUO, sp, 1) for sp in tempi]
    out += [('komma', None, sp, 1) for sp in tempi] + [('ohne', '', sp, 1) for sp in tempi]
    out += [('tashuo', TASHUO, sp, TRIES) for sp in tempi]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--voice', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--shard', default='0/1'); ap.add_argument('--tempi')
    ap.add_argument('--ids', help='nur diese IDs (Komma), z. B. für den Nachbau'); ap.add_argument('--gruendlich', action='store_true')
    a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
    tempi = [float(x) for x in a.tempi.split(',')] if a.tempi else list(SPEEDS)
    if sn > 1:
        import torch; torch.set_num_threads(1)
    out = Path(a.out); (out / 'sentences').mkdir(parents=True, exist_ok=True)
    log = out / f'sentences.{si}.jsonl'
    have = {json.loads(l)['id'] for f in out.glob('sentences.*.jsonl') for l in open(f, encoding='utf8')}
    sents = [s for f in a.files for s in json.load(open(f, encoding='utf8'))['sentences']]
    sents = [s for j, s in enumerate(sents) if j % sn == si and s['id'] not in have and (not a.ids or s['id'] in a.ids.split(','))]
    sv = SV()
    with open(log, 'a', encoding='utf8') as L:
        for s in sents:
            t0 = time.time(); p, zh, best = s['spoken'], s['zh'], None
            for name, pre, sp, tries in plan(a.voice, p, tempi, a.gruendlich):
                for rep in range(tries):
                    r = lib.sentence(a.voice, p, sp, pre != '', POST_MS, pre=pre or None)
                    seg, times, gain, info = process_raw(r, r['a'], a.voice)
                    seg, times = trim_front(seg, times)
                    b = K.to_mp3(finish(seg, gain)); y = lib.decode(b)
                    h = sv(b); j = score(h, zh)
                    if best is None or j > best[0]:
                        best = (j, b, y, times, h, f'{name}/{sp}' + (f'/{rep}' if tries > 1 else ''), info)
                    if j == 2:
                        break
                if best[0] == 2:
                    break
            j, b, y, times, h, how, info = best
            f = f'sentences/{s["id"]}.mp3'; (out / f).write_bytes(b)
            rec = {'id': s['id'], 'f': f, 'p': p, 'd': len(y) * 1000 // lib.SR, 't': times_ms(times, y), 'ok': j > 0,
                   'v': a.voice, 'judge': j, 'gehoert': h, 'fassung': how, **info, 'sek': round(time.time() - t0, 1)}
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(s['id'], j, how, '' if j == 2 else h, rec['sek'], file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
