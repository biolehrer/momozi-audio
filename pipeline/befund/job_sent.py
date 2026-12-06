"""Satzdateien überarbeiten (Prüfbericht 06.12.2026):
- zf_001, Satz beginnt mit 3. Ton: neue Fassung mit Anlauf „我说，“ (Anfangssilbe sonst zu hoch, 哪个 → 那个),
  sonst bisherige Fassung;
- sonst bisherige Fassung gleich neu erzeugen (Korrelation > 0,95), notfalls aus der MP3 (umkodiert);
- Brummen am Anlaut schneiden, Pausen an Satzzeichen innerhalb der Zeile (Komma 180 ms, Satzende 350 ms),
  Stille am Ende auf ~100 ms, einmal kodieren; Wortzeiten in Abspielzeit (+46 ms Kodierverzögerung).
  python job_sent.py --liste todo.tsv --out out_sent --shard i/n     (todo.tsv: v<TAB>id)
"""
import os
import argparse, json, re, sys, time
from pathlib import Path
import numpy as np, parselmouth
sys.path.insert(0, str(Path(__file__).parent))
import lib, hum, post
from lib import K, P, SR
sys.path.insert(0, str(lib.PIPE))
from build_sentences import judge, VARIANTS, POST_MS  # noqa: E402

BASE = Path(os.environ.get('AUDIO_BASE', Path(__file__).resolve().parents[2]))  # Datenbank vor der Nachbesserung
WOSHUO = K.pinyin_to_phonemes('wo3 shuo1') + ','


def zh_texts():
    out = {}
    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get('id'), str) and isinstance(x.get('zh'), str):
                out.setdefault(x['id'], x['zh'])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for f in sorted(Path(os.environ.get('MOMOZI_V2', '../momozi-v2')) / 'content'.rglob('*.json')):
        try:
            walk(json.load(open(f, encoding='utf8')))
        except Exception:
            pass
    return out


def first_tone(p):
    m = re.search(r'[a-z]+([1-5])', p)
    return int(m.group(1)) if m else 0


def tidy_gain(seg):
    rms = float(np.sqrt(np.mean(seg ** 2))) or 1.0
    peak = float(np.max(np.abs(seg))) or 1.0
    return min(K.TARGET_RMS / rms, K.PEAK_LIMIT / peak)


def finish(seg, gain):
    """wie K.tidy, aber mit vorgegebener Verstärkung (Lautstärke wie die bisherige Fassung)"""
    x = (seg * gain).astype(np.float32)
    fade = min(len(x), int(SR * 0.04)); x[-fade:] *= np.linspace(1, 0, fade)
    fi = min(len(x), int(SR * 0.004)); x[:fi] *= np.linspace(0, 1, fi)
    pad = np.zeros(int(SR * 0.1), dtype=np.float32)
    return np.concatenate([pad, x, pad])


def f0_first(y, t0, t1, voice):
    lo, hi = (120, 450) if voice.startswith('zf') else (60, 260)
    snd = parselmouth.Sound(y.astype(np.float64), SR); p = snd.to_pitch_ac(time_step=0.005, pitch_floor=lo, pitch_ceiling=hi)
    f = p.selected_array['frequency']; t = p.xs(); v = f[f > 0]
    if len(v) < 10:
        return None
    m = (t >= t0) & (t <= t1) & (f > 0)
    return round(float(np.mean(12 * np.log2(f[m] / np.median(v)))), 2) if m.sum() > 3 else None


class SV:
    def __init__(self):
        from asr import SenseVoice
        self.sv = SenseVoice()

    def __call__(self, b):
        r = self.sv.rec.create_stream(); r.accept_waveform(16000, lib.y16(b)); self.sv.rec.decode_stream(r)
        return re.sub(r'[^一-鿿]', '', r.result.text)


DEHUM_M = set()


def process_raw(r, a0, voice, sid=None):
    """Roh-Erzeugung -> (seg, Wortzeiten s ab seg-Anfang, Info); Brummen, Pausen, Ende"""
    info = {}
    audio = r['audio']; ps = r['ps']
    seg0, _ = lib.sentence_seg(r, a=a0)
    gain = tidy_gain(seg0)
    new_a, hp = a0, None
    if (ps[0] in hum.STOP_PH or ps[0] in hum.FRIC_PH) and (voice == 'zf_001' or sid in DEHUM_M):
        o = len(r['pre']); vst = r['step'](o + 1)  # Ende des ersten Lauts
        new_a, hp, hi = hum.dehum(audio, a0, vst, ps[0], post.peak_energy(seg0))
        info['brummen'] = hi
        audio = hum.apply_hp(audio, hp)
    ins, pi = post.pause_inserts(r, new_a, audio)
    if pi:
        info['pausen'] = pi
    audio = post.soften(audio, ins)
    rr = dict(r); rr['audio'] = audio
    seg, times = lib.sentence_seg(rr, a=new_a, inserts=ins)
    seg = post.trim_tail(seg)
    return seg, times, gain, info


def times_ms(times, y):
    """Wortzeiten in Abspielzeit (ms): +100 ms Rand +46 ms Kodierverzögerung; letztes Ende höchstens hörbares Ende"""
    off = 0.1 + post.DELAY / SR
    t = [[int(round((a + off) * 1000)), int(round((b + off) * 1000))] for a, b in times]
    end = post.audible_end(y) * 1000 // SR + 30
    if t:
        t[-1][1] = int(max(t[-1][0] + 50, min(t[-1][1], end)))
    return t


def match_take(voice, p, want):
    """bisherige Fassung gleich neu erzeugen -> (r, (lead, sp)) oder (None, None)"""
    L = len(want)
    for lead, sp in VARIANTS:
        try:
            ps, _ = lib.satz.sentence_phonemes(p)
            full = (K.LEAD if lead else '') + ps
            dur = lib.predict(voice, full, sp)
            cum = np.concatenate([[0], np.cumsum(dur)])
            last = len(full.rstrip(' ,.?!:;'))
            est = (int(cum[last + 1]) - K.OFFSET_STEPS) * lib.STEP + int(SR * POST_MS / 1000)
            st0 = (int(cum[len(K.LEAD) + 1]) - K.OFFSET_STEPS) * lib.STEP if lead else 0
            est -= st0
            import math
            if abs(math.ceil((est + 4800 + 1105) / 576) * 576 - L) > 4000:
                continue
            r = lib.sentence(voice, p, sp, lead, POST_MS)
        except Exception:
            continue
        seg, _ = lib.sentence_seg(r)
        y = lib.decode(lib.mp3(seg))
        if lib.same(y, want):
            return r, (lead, sp)
    return None, None


def transcode_path(want, e, ps0, dehum_on=True):
    """keine gleiche Fassung gefunden: aus der dekodierten MP3 arbeiten (wird einmal umkodiert)"""
    x = want[post.DELAY:].astype(np.float32)  # entspricht tidy-Ausgabe (100 ms Rand vorn)
    pad = int(0.1 * SR)
    info = {'umkodiert': True}
    body = x[pad:]
    # Brummen am Anfang
    a0 = 0
    if (ps0 in hum.STOP_PH or ps0 in hum.FRIC_PH) and dehum_on:
        new_a, hp, hi = hum.dehum(body, 0, int(0.25 * SR), ps0, post.peak_energy(body))
        info['brummen'] = hi; body = hum.apply_hp(body, hp); a0 = new_a
    t = [[a / 1000 - 0.1, b / 1000 - 0.1] for a, b in e['t']]
    # Pausen: zwischen Wörtern mit Satzzeichen (aus p), leisester Abschnitt zwischen Wortende und nächstem Wortanfang
    marks = {}
    # Wortzählung wie satz.sentence_phonemes
    words, word = [], []
    for part in e['p'].replace('/', ' / ').split():
        if part in post.PAUSE or part == '/':
            if word:
                words.append(word); word = []
            if part in post.PAUSE and words:
                marks.setdefault(len(words) - 1, []).append(part)
        else:
            word.append(part)
    if word:
        words.append(word)
    peak = np.sqrt(np.max(np.convolve(body.astype(np.float64) ** 2, np.ones(240) / 240, mode='valid')))
    ins, pi = [], []
    for wi, ms in marks.items():
        if wi + 1 >= len(t):
            continue
        x0, x1 = int(t[wi][1] * SR), int(t[wi + 1][0] * SR)
        x0, x1 = max(a0, x0), max(a0 + 240, x1)
        w = body[x0:x1].astype(np.float64)
        en = np.convolve(w ** 2, np.ones(240) / 240, mode='valid')
        pos = x0 + (int(np.argmin(en)) + 120 if len(en) else (x1 - x0) // 2)
        thr = peak * 10 ** (-40 / 20)
        q = lambda i: np.sqrt(np.mean(body[max(0, i - 60): i + 60].astype(np.float64) ** 2)) < thr
        lo, hi_ = pos, pos
        while lo - 120 > a0 and q(lo - 120): lo -= 120
        while hi_ + 120 < len(body) and q(hi_ + 120): hi_ += 120
        target = max(post.PAUSE[c] for c in ms); have = (hi_ - lo) / SR
        add = int(round(max(0.0, target - have) * SR))
        pi.append({'zeichen': ''.join(ms), 'vorher_ms': int(have * 1000), 'plus_ms': int(add * 1000 / SR)})
        if add > 0:
            ins.append((pos, add))
    if pi:
        info['pausen'] = pi
    body = post.soften(body, ins)
    for pos, n in sorted(ins, reverse=True):
        body = np.concatenate([body[:pos], np.zeros(n, dtype=body.dtype), body[pos:]])
        t = [[a + (n / SR if a * SR >= pos else 0), b + (n / SR if b * SR > pos else 0)] for a, b in t]
    body = body[a0:]
    t = [[max(0.0, a - a0 / SR), max(0.0, b - a0 / SR)] for a, b in t]
    body = post.trim_tail(body)
    return body, [tuple(x) for x in t], 1.0, info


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
    log = out / f'sent.{si}.jsonl'
    done = {(j['v'], j['id']) for f in out.glob('sent.*.jsonl') for j in map(json.loads, open(f, encoding='utf8'))}
    IDX = {'f': json.load(open(BASE / 'index.json', encoding='utf8'))['sentences'],
           'm': json.load(open(BASE / 'index-m.json', encoding='utf8'))['sentences']}
    import csv
    for row in csv.DictReader(open(os.environ['BEFUND_CSV'], encoding='utf-8-sig'), delimiter=';'):
        if 'Brummen' in row['Befund'] and row['Stimme'].startswith('Mann') and row['Art'] == 'Satz':
            DEHUM_M.add(row['Schlüssel'])
    ZH = zh_texts(); sv = SV()
    with open(log, 'a', encoding='utf8') as L:
        for v, sid in todo:
            if (v, sid) in done:
                continue
            t0 = time.time()
            e = IDX[v][sid]; voice = e.get('v') or ('zf_001' if v == 'f' else 'zm_013'); p = e['p']; zh = ZH.get(sid)
            old_b = (BASE / e['f']).read_bytes(); want = lib.decode(old_b)
            heard_old = sv(old_b); j_old = judge(heard_old, zh) if zh else None
            rec = {'v': v, 'id': sid, 'voice': voice, 'p': p, 'alt': e['f'], 'gehoert_alt': heard_old, 'judge_alt': j_old}
            seg = None
            ps0 = lib.satz.sentence_phonemes(p)[0][0]
            # 1) Anfangssilbe im 3. Ton (nur Hauptstimme): neue Fassung mit „我说，“
            if voice == 'zf_001' and first_tone(p) == 3 and zh:
                f_old = f0_first(want, (e['t'][0][0] + 46) / 1000, (e['t'][0][1] + 46) / 1000, voice)
                rec['f0_alt'] = f_old
                for sp in (0.85, 0.8, 0.9, 0.95):
                    r = lib.sentence(voice, p, sp, True, POST_MS, pre=WOSHUO)
                    s_, t_, g_, inf = process_raw(r, r['a'], voice, sid)
                    b = K.to_mp3(finish(s_, g_))
                    y = lib.decode(b); tt = times_ms(t_, y)
                    f_new = f0_first(y, tt[0][0] / 1000, tt[0][1] / 1000, voice)
                    h = sv(b); jn = judge(h, zh)
                    ok = jn == 2 and f_new is not None and (f_old is None or f_new <= f_old - 0.8 or f_new <= 0.5)
                    rec.setdefault('versuche', []).append({'tempo': sp, 'f0': f_new, 'gehoert': h, 'judge': jn})
                    if ok:
                        seg, times, gain, info = s_, t_, g_, inf
                        rec.update({'fassung': f'woshuo/{sp}', 'f0_neu': f_new, 'gehoert': h, 'judge': jn}); break
            # 2) bisherige Fassung gleich neu erzeugen
            if seg is None:
                r, prm = match_take(voice, p, want)
                if r is not None:
                    seg, times, gain, info = process_raw(r, r['a'], voice, sid)
                    rec['fassung'] = f'gleich/{prm[0]}/{prm[1]}'
                else:
                    seg, times, gain, info = transcode_path(want, e, ps0, voice == 'zf_001' or sid in DEHUM_M)
                    rec['fassung'] = 'umkodiert'
            b = K.to_mp3(finish(seg, gain))
            y = lib.decode(b)
            if 'gehoert' not in rec:
                rec['gehoert'] = sv(b); rec['judge'] = judge(rec['gehoert'], zh) if zh else None
            rec.update(info)
            rec['t'] = times_ms(times, y); rec['d'] = len(y) * 1000 // SR
            if ps0 in hum.STOP_PH or ps0 in hum.FRIC_PH:
                rec['screen_alt'] = hum.screen(want, ps0); rec['screen_neu'] = hum.screen(y, ps0)
            if zh and j_old is not None and rec['judge'] is not None and rec['judge'] < j_old:
                rec['verworfen'] = 'Erkennung schlechter als bisher'
            else:
                fn = f'{v}-{sid}.mp3'; (out / 'mp3' / fn).write_bytes(b); rec['neu'] = fn
            rec['sek'] = round(time.time() - t0, 1)
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(sid, v, rec['fassung'], rec.get('judge'), rec.get('verworfen', ''), rec['sek'], file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
