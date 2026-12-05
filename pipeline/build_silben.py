"""Silbentabelle (Pinyin-Bereich der App): jede Silbe in Ton 1–4 als eigene Datei.

  .venv/bin/python build_silben.py --liste silben-tabelle.txt --repo ../momozi-audio --out out_silben [--shard i/n] [--limit N]

- Gibt es schon einen Einsilber der Hauptstimme mit genau dieser Silbe (z. B. 妈|ma1), verweist der Index auf dessen Datei;
  das erledigt build_index.py (Abschnitt "syllables", Feld "w" = Quellwort). Hier entstehen nur die übrigen.
- Verfahren wie bei den Einsilbern (VERFAHREN.md): Rahmen + Dehnung im Modell, Auswahl nach Tonmaß (build_ton.score).
  Silben ohne Anfangskonsonant (a e o w y): nur die Tonziffer dehnen (build_ton.NURTON), sonst klingt der Vokal nach „a“.
- Prüfung: SenseVoice muss die Silbe samt Ton hören (irgendein Zeichen mit dieser Lesung). Klappt das bei keiner Fassung,
  zählt die gleiche Silbe ohne Ton, sonst die Fassung mit dem besten Tonmaß; beides steht als "pruefung" im Protokoll.
"""
import argparse, io, json, sys
from pathlib import Path
import soundfile as sf
import ki_aussprache as K, ki_pruefen as P, build_ton as B
from asr import SenseVoice
from kokoro import KModel, KPipeline

VOWEL_START = tuple('aeowy')


def existing(idx):
    """Silbe+Ton -> Schlüssel eines vorhandenen Einsilbers der Hauptstimme (niedrigste Stufe zuerst)"""
    out = {}
    for k, v in sorted(idx.items(), key=lambda kv: kv[1]['f']):
        s, n = k.split('|')
        if len(s) == 1 and 'v' not in v and n[-1] in '1234' and ' ' not in n:
            out.setdefault(n.lower(), k)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--liste', required=True); ap.add_argument('--repo', default='../momozi-audio')
    ap.add_argument('--out', default='out_silben'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int)
    ap.add_argument('--keys', help='nur diese Schlüssel (Komma), auch wenn schon gebaut'); ap.add_argument('--breit', action='store_true', help='alle Fassungen, alle prüfen')
    ap.add_argument('--voice', default='zf_001'); ap.add_argument('--alle', action='store_true', help='auch Silben mit vorhandenem Einsilber bauen (Männerstimme: keine Verweise)')
    ap.add_argument('--max-dehnung', type=float, default=9)
    a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
    if sn > 1:
        import torch; torch.set_num_threads(1)
    repo, out = Path(a.repo), Path(a.out); (out / 'pinyin').mkdir(parents=True, exist_ok=True)
    idx = json.load(open(repo / 'index.json', encoding='utf8'))['words']
    have = {} if a.alle else existing(idx)
    syl = [l.strip() for l in open(a.liste, encoding='utf8') if l.strip() and not l.startswith('#')]
    keys = [f'{s}{t}' for s in syl for t in '1234' if f'{s}{t}' not in have]
    log = out / f'silben.{si}.jsonl'
    done = {json.loads(l)['k'] for f in out.glob('silben.*.jsonl') for l in open(f, encoding='utf8')}
    todo = [k for j, k in enumerate(keys) if j % sn == si and k not in done][: a.limit]
    if a.keys: todo = a.keys.split(',')
    print(f'{len(have)} vorhanden, {len(keys)} zu bauen, davon hier {len(todo)}', file=sys.stderr, flush=True)
    m = KModel(repo_id=K.REPO_ID).eval(); pk = KPipeline(lang_code='z', repo_id=K.REPO_ID, model=m).load_voice(a.voice); sv = SenseVoice()
    with open(log, 'a', encoding='utf8') as L:
        for i, k in enumerate(todo):
            tone = int(k[-1]); ps = K.pinyin_to_phonemes(k); meta = {'s': '＿', 'n': k}
            nurton = k.startswith(VOWEL_START)
            var = B.NURTON if nurton else [v for v in B.VAR if not (tone == 3 and v[2] < 1.5) and v[2] <= a.max_dehnung]
            if a.breit: var = B.NURTON + B.VAR_V
            if nurton and a.max_dehnung < 2.0:  # Bio 5.12.: gedehnte Tonziffer hängt bei der Männerstimme ein „yie“/„h“ an
                nurton = False; var = [v for v in B.VAR_V if v[2] <= a.max_dehnung] or [v for v in B.VAR if v[2] <= a.max_dehnung]
            cands = []
            for c, sp, st in var:
                ini = K.INITIALS
                K.LEAD, K.POST_MS = P.lead_for(K, B.CAR[c] if c in B.CAR else B.CAR_V[c], ps), 260
                if nurton and (c, sp, st) in B.NURTON: K.INITIALS = set(ini) | set(ps[:-1])
                try:
                    y = K.synthesize(m, pk, ps, sp, st)
                except Exception:
                    continue
                finally:
                    K.LEAD, K.POST_MS = ',', 140; K.INITIALS = ini
                b = K.to_mp3(K.tidy(y)); y16 = P.resample_16k(sf.read(io.BytesIO(b), dtype='float32')[0], K.SAMPLE_RATE)
                cands.append((B.score(B.contour(y16), tone), f'{c}/{sp}/{st}', b, y16))
            if nurton:  # feste Reihenfolge wie bei den Einsilbern (Hörprobe 我, Fassung B)
                order = cands
            else:
                order = sorted(cands, key=lambda x: -x[0])
            pick, how, loose = None, None, None
            for sc, name, b, y16 in (sorted(cands, key=lambda x: -x[0]) if a.breit else order[:8]):
                r = sv.evaluate([meta], [y16])[0]
                if P.heard_well(r) and sc > -99:
                    pick, how = (sc, name, b), 'ton'; break
                if loose is None and r['cls'] == 'gleiche_lesung' and sc > -99:
                    loose = (sc, name, b)
            if pick is None and loose:
                pick, how = loose, 'silbe'
            if pick is None and cands:
                best = max(cands, key=lambda x: x[0]); pick, how = best[:3], 'nur_tonmass'
            rec = {'k': k, 'fassung': pick[1] if pick else None, 'ton': round(pick[0], 2) if pick else None, 'pruefung': how}
            if pick:
                f = f'pinyin/{k}.mp3'; (out / f).write_bytes(pick[2]); rec['f'] = f
                rec['d'] = len(sf.read(io.BytesIO(pick[2]))[0]) * 1000 // K.SAMPLE_RATE
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(f'{i + 1}/{len(todo)} {k} {rec["fassung"]} {how}', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
