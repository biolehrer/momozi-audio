"""Brummen vor stimmlosem Anlaut (Frau): Wort/Silbe gleich neu erzeugen, vor der Lösung schneiden, stimmhaften Rest im
Reibegeräusch per Hochpass entfernen, Stille am Ende ~100 ms, einmal kodieren (notfalls aus der MP3, umkodiert).
  python job_hum.py --liste todo_hum.tsv --out out_hum --shard i/n   (Zeilen: art<TAB>schlüssel)
"""
import os
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import lib, hum, post, match
from lib import K, P, SR
from job_sent import tidy_gain, finish

BASE = Path(os.environ.get('AUDIO_BASE', Path(__file__).resolve().parents[2]))  # Datenbank vor der Nachbesserung


def from_match(r, ps):
    seg0 = r['seg']; gain = tidy_gain(seg0)
    vst = post.vowel_start_word(r)
    new_a, hp, info = hum.dehum(r['audio'], r['a'], vst, ps[0], post.peak_energy(seg0))
    au = hum.apply_hp(r['audio'], hp)
    seg = au[new_a:r['b']].copy()
    if ps[0] not in K.INITIALS:
        n = min(len(seg), int(SR * K.SOFT_ONSET_MS / 1000)); seg[:n] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    nf = min(len(seg), 24); seg[:nf] *= np.linspace(0, 1, nf)
    return post.trim_tail(seg), gain, info


def from_mp3(want, ps):
    x = want[post.DELAY:].astype(np.float32); pad = int(0.1 * SR)
    body = x[pad:]
    new_a, hp, info = hum.dehum(body, 0, int(0.25 * SR), ps[0], post.peak_energy(body))
    body = hum.apply_hp(body, hp)[new_a:].copy()
    nf = min(len(body), 24); body[:nf] *= np.linspace(0, 1, nf)
    info['umkodiert'] = True
    return post.trim_tail(body), 1.0, info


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
    log = out / f'hum.{si}.jsonl'
    done = {j['k'] for f in out.glob('hum.*.jsonl') for j in map(json.loads, open(f, encoding='utf8'))}
    IX = json.load(open(BASE / 'index.json', encoding='utf8'))
    from asr import SenseVoice
    sv = SenseVoice()
    with open(log, 'a', encoding='utf8') as L:
        for art, k in todo:
            if k in done:
                continue
            t0 = time.time()
            e = IX['syllables' if art == 'silbe' else 'words'][k]
            s, n = ('＿', k) if art == 'silbe' else k.split('|')
            ps = K.pinyin_to_phonemes(n); meta = {'s': s, 'n': n}
            old_b = (BASE / e['f']).read_bytes(); want = lib.decode(old_b)
            prm, r = match.match('zf_001', ps, want)
            if r is not None:
                seg, gain, info = from_match(r, ps); how = 'gleich/' + '/'.join(map(str, prm))
            else:
                seg, gain, info = from_mp3(want, ps); how = 'umkodiert'
            b = K.to_mp3(finish(seg, gain)); y = lib.decode(b)
            ro, rn = sv.evaluate([meta, meta], [lib.y16(old_b), lib.y16(b)])
            rec = {'art': art, 'k': k, 'alt': e['f'], 'fassung': how, 'brummen': info,
                   'screen_alt': hum.screen(want, ps[0]), 'screen_neu': hum.screen(y, ps[0]),
                   'sv_alt': ro['asr'], 'sv': rn['asr'], 'ok_alt': P.heard_well(ro), 'ok': P.heard_well(rn),
                   'd': len(y) * 1000 // SR}
            if rec['ok_alt'] and not rec['ok']:
                rec['verworfen'] = 'Erkennung schlechter'
            else:
                fn = f'{art}-{hashlib.md5(k.encode()).hexdigest()[:10]}.mp3'; (out / 'mp3' / fn).write_bytes(b); rec['neu'] = fn
            rec['sek'] = round(time.time() - t0, 1)
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(k, how, rec['screen_alt'], '->', rec['screen_neu'], rec.get('verworfen', ''), file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
