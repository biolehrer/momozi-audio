"""r-Wörter der Frauenstimme (nach Bios Hörprobe zu 人, 06.12.2026): je Wort natürliche Fassungen, gefiltert nach Tonregeln
und Erkennung, sortiert nach Harmonizität im r-Teil (so wurde 人 A gefunden). Ergebnis zur Hörprobe; übernommen wird nur, was der Projektinhaber wählt (build_befund.py --ton … --nur-neu).
  python r_lauf.py --out out_r --shard i/n  WORT|pinyin ..."""
import argparse, itertools, json, os, sys
from pathlib import Path
import numpy as np, parselmouth
sys.path.insert(0, str(Path(__file__).parent))
import lib, job_ton as J
from lib import K, P, SR

BASE = Path(os.environ.get('AUDIO_BASE', Path(__file__).resolve().parents[2]))  # Datenbank vor der Nachbesserung


def hnr(y, a, b):
    h = parselmouth.Sound(np.asarray(y, dtype=np.float64), SR).to_harmonicity_cc(time_step=0.005, minimum_pitch=120)
    v = h.values[0]; t = h.xs(); m = (t >= a) & (t <= b) & (v > -100)
    return round(float(np.mean(v[m])), 1) if m.sum() else -99.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--shard', default='0/1')
    ap.add_argument('keys', nargs='+')
    a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
    import torch
    torch.set_num_threads(1)
    out = Path(a.out); (out / 'mp3').mkdir(parents=True, exist_ok=True)
    from asr import SenseVoice
    sv = SenseVoice()
    IX = json.load(open(BASE / 'index.json', encoding='utf8'))['words']
    with open(out / f'r.{si}.jsonl', 'a', encoding='utf8') as L:
        for j, k in enumerate(a.keys):
            if j % sn != si:
                continue
            s, n = k.split('|'); ps = K.pinyin_to_phonemes(n); tones = [int(c) for c in ps if c.isdigit()]
            syl = n.split(); ri = next(i for i, x in enumerate(syl) if x.startswith('r'))
            meta = {'s': s, 'n': n}
            mono = len(tones) == 1
            grid = itertools.product(['kan', 'nian', 'shuo', 'du', 'xie'], [0.8, 0.85, 0.9], [1.5, 1.7, 2.0] if mono else [1.0, 1.15])
            best = None; n_ok = 0
            for car, sp, st in grid:
                c = (car, sp, st, None, 1.0, None)
                r = J.synth('zf_001', ps, c)
                b, spans, _ = J.finish_word('zf_001', ps, r, True)
                bad, met = J.measure(b, spans, 'zf_001', tones)
                if bad:
                    continue
                rs = sv.evaluate([meta], [lib.y16(b)])[0]
                if not P.heard_well(rs):
                    continue
                n_ok += 1
                y = lib.decode(b); x0, x1 = spans[ri]; x1 = min(x1, J.voiced_end(y, 'zf_001'))
                h = hnr(y, x0, x0 + 0.4 * (x1 - x0))
                if best is None or h > best[0]:
                    best = (h, c, b, met)
            # alte Fassung
            yo = lib.decode((BASE / IX[k]['f']).read_bytes())
            rec = {'k': k, 'alt': IX[k]['f'], 'fassungen_ok': n_ok}
            if best:
                fn = f"r-{j:02d}.mp3"; (out / 'mp3' / fn).write_bytes(best[2])
                rec.update({'neu': fn, 'fassung': '/'.join(map(str, best[1])), 'hnr_r': best[0], 'werte': best[3]})
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(k, rec.get('fassung'), rec.get('hnr_r'), n_ok, file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
