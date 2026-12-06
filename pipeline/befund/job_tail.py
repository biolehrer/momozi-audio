"""Zweiter Durchgang für die zurückgestellten Folgesilben-Fassungen (Hörprobe 06.12.2026): letzte Silbe gedehnt (nur die
Laute, nicht die Tonziffer), Schnitt in der Verschlusspause der Folgesilbe. 1. Ton am Ende: die letzte Silbe muss
mindestens so lang klingen wie die erste. Leichter Ton am Ende: keine Dehnung.
  python job_tail.py --liste todo_tail.tsv --out out_tail --shard i/n     (Zeilen: stimme<TAB>art<TAB>schlüssel)"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import lib, hum, post, tail2, job_ton as J
from lib import K, P, SR
from job_sent import tidy_gain, finish

T1 = [('nian', 0.8, 2.5, False, 'ta', 1.0), ('nian', 0.8, 3.0, False, 'ta', 1.0), ('nian', 0.8, 2.0, True, 'ta', 1.0),
      ('nian', 0.85, 2.5, False, 'ta', 1.0), ('nian', 0.8, 2.5, False, 'ba', 1.0), ('shuo', 0.8, 2.5, False, 'ta', 1.0)]
T5 = [('nian', 0.8, 1.0, False, 'ta', 1.25), ('nian', 0.8, 1.0, False, 'ta', 1.0), ('nian', 0.85, 1.0, False, 'ta', 1.25),
      ('nian', 0.8, 1.0, False, 'ta', 1.5)]


def finish_tail(voice, ps, r):
    seg = r['seg']; gain = tidy_gain(seg); a, audio = r['a'], r['audio']; info = {}
    shift = 0
    if voice == 'zf_001' and (ps[0] in hum.STOP_PH or ps[0] in hum.FRIC_PH):
        o = 1 + len(r['lead']); vst = lib.STEP * (int(r['dur'][: o + 1].sum()) - K.OFFSET_STEPS)
        new_a, hp, info = hum.dehum(audio, a, vst, ps[0], post.peak_energy(seg))
        au = hum.apply_hp(audio, hp)
        seg = au[new_a:r['b']].copy(); shift = new_a - a
        nf = min(len(seg), 24); seg[:nf] *= np.linspace(0, 1, nf)
        n = int(0.012 * SR); seg[-n:] *= np.linspace(1, 0, n)
    seg = post.trim_tail(seg)
    b = K.to_mp3(finish(seg, gain))
    off = 0.1 + post.DELAY / SR
    spans = [((x - shift) / SR + off, (y - shift) / SR + off) for x, y in r['spans']]
    return b, spans, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--liste', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1')
    a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
    import torch
    if sn > 1:
        torch.set_num_threads(1)
    out = Path(a.out); (out / 'mp3').mkdir(parents=True, exist_ok=True)
    todo = [l.rstrip('\n').split('\t') for l in open(a.liste, encoding='utf8') if l.strip()]
    todo = [x for j, x in enumerate(todo) if j % sn == si]
    done = {(j['v'], j['k']) for f in out.glob('tail.*.jsonl') for j in map(json.loads, open(f, encoding='utf8'))}
    from asr import SenseVoice
    sv = SenseVoice()
    with open(out / f'tail.{si}.jsonl', 'a', encoding='utf8') as L:
        for v, art, k in todo:
            if (v, k) in done:
                continue
            t0 = time.time(); voice = 'zf_001' if v == 'f' else 'zm_013'
            s, n = k.split('|'); ps = K.pinyin_to_phonemes(n); tones = [int(c) for c in ps if c.isdigit()]
            rec = {'v': v, 'art': art, 'k': k}; tried = []; chosen = None
            for car, sp, last, dg, tl, q in (T5 if tones[-1] == 5 else T1):
                r = tail2.synth_tail(voice, ps, car=car, sp=sp, last=last, tail=tl, quick=q, digit=dg)
                b, spans, hinfo = finish_tail(voice, ps, r)
                bad, met = J.measure(b, spans, voice, tones)
                y = lib.decode(b); ve = J.voiced_end(y, voice)
                lastd = ve - spans[-1][0]; firstd = spans[0][1] - spans[0][0]
                if tones[-1] == 1 and lastd < 1.05 * firstd:
                    bad = bad + ['letzte_silbe_kurz']
                c = (car, sp, last, dg, tl, q)
                if bad:
                    tried.append({'c': c, 'regeln': bad, 'letzte_ms': round(lastd * 1000)}); continue
                rs = sv.evaluate([{'s': s, 'n': n}], [lib.y16(b)])[0]
                tried.append({'c': c, 'regeln': [], 'sv': rs['asr'], 'ok': P.heard_well(rs), 'letzte_ms': round(lastd * 1000)})
                if P.heard_well(rs):
                    chosen = (c, b, met, hinfo, rs, r['how']); break
            rec['versuche'] = tried
            if chosen:
                c, b, met, hinfo, rs, how = chosen
                fn = f'{v}-{art}-{hashlib.md5(k.encode()).hexdigest()[:10]}.mp3'; (out / 'mp3' / fn).write_bytes(b)
                rec.update({'neu': fn, 'fassung': '/'.join(map(str, c)), 'schnitt': how, 'werte': met, 'brummen': hinfo,
                            'sv': rs['asr'], 'stimme': voice, 'd': len(lib.decode(b)) * 1000 // SR})
            rec['sek'] = round(time.time() - t0, 1)
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(v, k, rec.get('fassung'), rec['sek'], file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
