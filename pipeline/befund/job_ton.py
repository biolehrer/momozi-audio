"""Wörter und Silben mit falschem Tonverlauf neu erzeugen (Prüfbericht 06.12.2026, Abschnitte 4, 5, 9):
natürliche Modellfassungen in fester Reihenfolge (Rahmen × Tempo × Dehnung im Modell, bei neutralem Ton schnellere leichte
Silbe, bei 1. Ton am Wortende mit Folgesilbe statt Satzende), je Fassung mit Praat und SenseVoice geprüft.
Genommen wird die erste Fassung (Rangfolge: Regeln, dann Nähe zum Standard 念/0,8), die alle Tonregeln erfüllt und sicher
gehört wird. Keine Tonformung. Danach Brummen-Schnitt (Frau), Stille am Ende ~100 ms, Lautstärke wie im Verfahren.
  python job_ton.py --liste todo_ton.tsv --out out_ton --shard i/n     (Zeilen: stimme<TAB>art<TAB>schlüssel<TAB>grund)
"""
import os
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import lib, hum, post, tone
from lib import K, P, SR
from job_sent import tidy_gain, finish

BASE = Path(os.environ.get('AUDIO_BASE', Path(__file__).resolve().parents[2]))  # Datenbank vor der Nachbesserung
CAR = {'nian': ['nian4'], 'shuo': ['shuo1'], 'du': ['du2'], 'xie': ['xie3'], 'gen': ['gen1'], 'kan': ['kan4'], 'woshuo': ['wo3 shuo1', ',']}
TOP = 14


TAILS = {'ta': 'ta1', 'ba': 'ba5', 'ke': 'ke3 yi3'}
FALLBACK_F = ('zf_007', 'zf_092')


def cands(ps, voice, tones, grund=''):
    """(Rahmen, Tempo, Dehnung, nurton, leichte Silbe schneller, Folgesilbe) in fester Reihenfolge"""
    male = voice.startswith('zm')
    mono = len(tones) == 1
    out = []
    if mono:
        if male:
            base = [('nian', 0.8, 1.0), ('nian', 0.85, 1.0), ('nian', 0.8, 1.15), ('shuo', 0.8, 1.0), ('nian', 0.85, 1.15),
                    ('du', 0.8, 1.0), ('shuo', 0.85, 1.15), ('nian', 0.8, 1.3), ('du', 0.85, 1.15), ('gen', 0.8, 1.0),
                    ('nian', 0.8, 1.5), ('shuo', 0.8, 1.5), ('nian', 0.85, 1.5), ('du', 0.8, 1.5)]
            if tones[0] == 3:  # 3. Ton: gedehnt, dazu „我说，“ davor (senkt den Beginn, vgl. Anfangssilbe der Frauenstimme)
                base = [x for x in base if x[2] >= 1.3] + [('woshuo', 0.8, 1.3), ('woshuo', 0.85, 1.5), ('woshuo', 0.8, 1.15)]
        else:
            base = [('nian', 0.8, 2.0), ('nian', 0.85, 2.0), ('nian', 0.8, 1.5), ('nian', 0.85, 1.5), ('shuo', 0.85, 2.0),
                    ('shuo', 0.8, 1.5), ('du', 0.8, 2.0), ('du', 0.85, 1.5), ('xie', 0.8, 1.7), ('gen', 0.85, 2.0),
                    ('nian', 0.8, 1.7), ('shuo', 0.8, 1.7), ('du', 0.8, 1.3), ('nian', 0.8, 1.3), ('nian', 0.8, 1.0)]
            if tones[0] == 3:
                base = [x for x in base if x[2] >= 1.5]
        out = [(c, sp, st, None, 1.0, None) for c, sp, st in base]
        if ps[0] not in K.INITIALS:  # ohne Anfangskonsonant: nur die Tonziffer dehnen (VERFAHREN.md)
            nt = [('gen', 0.85, 1.5), ('gen', 0.8, 1.5)] if male else [('gen', 0.85, 2.5), ('gen', 0.8, 2.5), ('shuo', 0.85, 2.5), ('gen', 0.85, 2.0)]
            out = out[:4] + [(c, sp, st, 'ton', 1.0, None) for c, sp, st in nt] + out[4:]
    else:
        base = [('nian', 0.8, 1.0), ('nian', 0.85, 1.0), ('shuo', 0.85, 1.0), ('nian', 0.8, 1.15), ('du', 0.85, 1.0),
                ('shuo', 0.8, 1.15), ('du', 0.8, 1.0), ('nian', 0.9, 1.0), ('gen', 0.85, 1.0), ('woshuo', 0.85, 1.0)]
        out = [(c, sp, st, None, 1.0, None) for c, sp, st in base]
        if 5 in tones:  # leichte Silbe schneller (kürzer, ohne eigenen Anstieg)
            q = [('nian', 0.8, 1.0, 1.25), ('nian', 0.8, 1.0, 1.5), ('shuo', 0.85, 1.0, 1.25), ('nian', 0.85, 1.0, 1.5),
                 ('du', 0.8, 1.0, 1.25), ('gen', 0.85, 1.0, 1.5), ('nian', 0.8, 1.0, 1.8)]
            # dazu: Wort mitten im Satz sprechen (Folgesilbe 他, davor schneiden): im Satz ist der leichte Ton in Ordnung
            # (Prüfbericht Abschnitt 4), am Satzende wird er gedehnt und steigt
            tq = [('nian', 0.8, 1.0, 1.0, 'ta'), ('nian', 0.8, 1.0, 1.25, 'ta'), ('nian', 0.85, 1.0, 1.0, 'ta')]
            out = [(c, sp, st, None, qq, None) for c, sp, st, qq in q] + [(c, sp, st, None, qq, tl) for c, sp, st, qq, tl in tq] + out
        if tones[-1] == 1:  # 1. Ton am Wortende: nicht als Satzende sprechen (sonst sackt er ab), vor der Folgesilbe schneiden
            t = [('nian', 0.8, 'ta'), ('nian', 0.85, 'ta'), ('nian', 0.8, 'ba'), ('shuo', 0.8, 'ta'), ('nian', 0.9, 'ta'), ('nian', 0.8, 'ke')]
            out = [(c, sp, 1.0, None, 1.0, tl) for c, sp, tl in t] + out
    return out


def make_full(ps, lead, sp, st, nurton, quick):
    full = lead + ps + K.TAIL
    ini = K.INITIALS
    if nurton == 'ton' and st != 1.0:
        ini = set(ini) | set(ps[:-1])
    s = lib.speed_tensor(full, ps, len(lead), sp, st, ini)
    if quick != 1.0:  # Laute der leichten Silben schneller
        import torch
        if not isinstance(s, torch.Tensor):
            s = torch.full((1, len(full) + 2), float(sp))
        s0 = 0
        for i, ch in enumerate(ps):
            if ch.isdigit():
                if ch == '5':
                    for j in range(s0, i + 1):
                        s[0, 1 + len(lead) + j] = float(s[0, 1 + len(lead) + j]) * quick
                s0 = i + 1
    return full, s


def syl_tokens(ps, lead):
    out, s0 = [], 0
    for i, ch in enumerate(ps):
        if ch.isdigit():
            out.append((1 + len(lead) + s0, 1 + len(lead) + i + 1)); s0 = i + 1
    return out


def default_dist(c):
    car, sp, st, nt, q, tl = c
    return (car != 'nian') * 1.0 + abs(sp - 0.8) * 10 + abs(st - 1.0) + (nt is not None) * 0.5 + abs(q - 1.0)


def synth(voice, ps, c):
    car, sp, st, nt, q, tl = c
    lead = P.lead_for(K, CAR[car], ps)
    full, s = make_full(ps, lead, sp, st, nt, q)
    if tl:
        import torch
        full = lead + ps + K.pinyin_to_phonemes(TAILS[tl]) + K.TAIL
        if isinstance(s, torch.Tensor):
            s = torch.cat([s[:, :-1], torch.full((1, len(full) + 2 - s.shape[1] + 1), float(sp))], 1)[:, :len(full) + 2]
    audio, dur = lib.run(voice, full, s)
    start = lib.STEP * (int(dur[: 1 + len(lead)].sum()) - K.OFFSET_STEPS)
    end = lib.STEP * (int(dur[: 1 + len(lead) + len(ps)].sum()) - K.OFFSET_STEPS)
    a = lib.onset_cut(audio, ps[0], start)
    b = min(len(audio), end + int(SR * (0.03 if tl else 0.26)))
    seg = audio[a:b].copy()
    if tl:  # im Verschluss der Folgesilbe schneiden, kurz ausblenden
        n = int(0.015 * SR); seg[-n:] *= np.linspace(1, 0, n)
    if ps[0] not in K.INITIALS:
        n = min(len(seg), int(SR * K.SOFT_ONSET_MS / 1000)); seg[:n] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    spans = []
    for x, y in syl_tokens(ps, lead):
        spans.append((lib.STEP * (int(dur[:x].sum()) - K.OFFSET_STEPS) - a, lib.STEP * (int(dur[:y].sum()) - K.OFFSET_STEPS) - a))
    return dict(audio=audio, dur=dur, a=a, b=b, seg=seg, spans=spans, lead=lead, start=start)


def finish_word(voice, ps, r, dehum_on):
    seg = r['seg']; gain = tidy_gain(seg); a, audio = r['a'], r['audio']
    info = {}
    if dehum_on and (ps[0] in hum.STOP_PH or ps[0] in hum.FRIC_PH):
        o = 1 + len(r['lead']); vst = lib.STEP * (int(r['dur'][: o + 1].sum()) - K.OFFSET_STEPS)
        new_a, hp, info = hum.dehum(audio, a, vst, ps[0], post.peak_energy(seg))
        audio = hum.apply_hp(audio, hp)
        seg = audio[new_a:r['b']].copy()
        nf = min(len(seg), 24); seg[:nf] *= np.linspace(0, 1, nf)
        shift = new_a - a
    else:
        shift = 0
    seg = post.trim_tail(seg)
    b = K.to_mp3(finish(seg, gain))
    off = 0.1 + post.DELAY / SR
    spans = [((x - shift) / SR + off, (y - shift) / SR + off) for x, y in r['spans']]
    return b, spans, info


def voiced_end(y, voice, sr=SR):
    """Ende des letzten stimmhaften Abschnitts (Praat) in Sekunden: Satzende-Silbe nicht mit Ausklang/Stille messen"""
    import parselmouth
    lo, hi = tone.RANGE.get(voice, (120, 450) if voice.startswith('zf') else (60, 260))
    p = parselmouth.Sound(np.asarray(y, dtype=np.float64), sr).to_pitch_ac(time_step=0.005, pitch_floor=lo, pitch_ceiling=hi)
    f = p.selected_array['frequency']; t = p.xs()
    v = np.where(f > 0)[0]
    return float(t[v[-1]]) + 0.01 if len(v) else len(y) / sr


def measure(b, spans, voice, tones):
    y = lib.decode(b)
    ve = voiced_end(y, voice)
    spans = list(spans)
    x, e = spans[-1]
    spans[-1] = (x, max(x + 0.05, min(e, ve)))
    cs = tone.audio_contours(y, spans, voice)
    durs = [y_ - x for x, y_ in spans]
    return tone.check(cs, tones, voice, durs)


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
    log = out / f'ton.{si}.jsonl'
    done = {(j['v'], j['k']) for f in out.glob('ton.*.jsonl') for j in map(json.loads, open(f, encoding='utf8'))}
    IX = {'f': json.load(open(BASE / 'index.json', encoding='utf8')), 'm': json.load(open(BASE / 'index-m.json', encoding='utf8'))}
    from asr import SenseVoice
    sv = SenseVoice()
    with open(log, 'a', encoding='utf8') as L:
        for v, art, k, grund in todo:
            if (v, k) in done:
                continue
            t0 = time.time()
            voice = 'zf_001' if v == 'f' else 'zm_013'
            sec = 'syllables' if art == 'silbe' else 'words'
            e = IX[v][sec].get(k)
            if art == 'silbe':
                s, n = '＿', k
            else:
                s, n = k.split('|')
            ps = K.pinyin_to_phonemes(n); tones = [int(ch) for ch in ps if ch.isdigit()]
            meta = {'s': s, 'n': n}
            rec = {'v': v, 'art': art, 'k': k, 'grund': grund, 'alt': e['f'] if e else None, 'alt_stimme': (e or {}).get('v')}
            # alte Fassung messen (Silbengrenzen grob: ganze Datei bzw. Hälften)
            if e and 'w' not in e:
                yb = (BASE / e['f']).read_bytes(); y = lib.decode(yb)
                st0 = post.audible_end(y)
                on = int(np.argmax(post.frame_db(y) > -40)) * 240
                if len(tones) == 1:
                    sp_old = [(on / SR, st0 / SR)]
                else:
                    edges = np.linspace(on, st0, len(tones) + 1) / SR
                    sp_old = list(zip(edges[:-1], edges[1:]))
                rec['regeln_alt'] = measure(yb, sp_old, voice, tones)[0]
                ro = sv.evaluate([meta], [lib.y16(yb)])[0]; rec['sv_alt'] = ro['asr']; rec['gehoert_alt'] = P.heard_well(ro)
            # Reihenfolge: Hauptstimme; bei Frauenwörtern, die bisher eine Ausweichstimme spricht (z. B. zm_009),
            # danach die Frauen-Ausweichstimmen (Entscheidung 6.12.: möglichst zf_001, sonst eine Frauenstimme)
            plan = [(voice, c) for c in cands(ps, voice, tones, grund)[:TOP]]
            if v == 'f' and rec['alt_stimme']:
                for fv in FALLBACK_F:
                    plan += [(fv, c) for c in cands(ps, fv, tones, grund)[:6]]
            chosen = None; tried = []; spare = None; rules_only = None
            for vo, c in plan:
                try:
                    r = synth(vo, ps, c)
                except Exception:
                    continue
                b, spans, hinfo = finish_word(vo, ps, r, vo == 'zf_001')
                bad, met = measure(b, spans, vo, tones)
                if bad and not (v == 'f' and rec['alt_stimme'] and spare is None):  # Erkennung nur, wo sie zählt
                    tried.append({'stimme': vo, 'c': c, 'regeln': bad, 'sv': None, 'ok': None}); continue
                rs = sv.evaluate([meta], [lib.y16(b)])[0]
                hw = P.heard_well(rs) if art != 'silbe' else (P.heard_well(rs) or rs.get('cls') in ('gleiche_lesung',))
                tried.append({'stimme': vo, 'c': c, 'regeln': bad, 'sv': rs['asr'], 'ok': hw})
                if hw and spare is None:
                    spare = (c, b, met, hinfo, rs, vo)
                if not bad and rules_only is None and vo == voice:
                    rules_only = (c, b, met, hinfo, rs, vo)
                if not bad and hw:
                    chosen = (c, b, met, hinfo, rs, vo); break
            # Silben, die die Erkennung schon in der alten Fassung nicht hört (seltene Silben wie nou1, miu1, eng4, ohne
            # gängiges Zeichen): hier entscheidet die Tonmessung allein, wie bei den nur_tonmass-Silben der Silbentabelle
            if not chosen and art == 'silbe' and not rec.get('gehoert_alt') and rules_only:
                chosen = rules_only; rec['nur_tonmass'] = True
            if not chosen and spare and rec['alt_stimme'] and not rec['alt_stimme'].startswith('zf'):
                chosen = spare; rec['regeln_offen'] = True  # Frauenstimme statt Männerstimme, Regeln nicht ganz erfüllt
            rec['versuche'] = tried
            if chosen:
                c, b, met, hinfo, rs, vo = chosen
                rec['stimme'] = vo
                import hashlib; fn = f'{v}-{art}-{hashlib.md5(k.encode()).hexdigest()[:10]}.mp3'
                (out / 'mp3' / fn).write_bytes(b)
                rec.update({'neu': fn, 'fassung': '/'.join(map(str, c)), 'werte': met, 'brummen': hinfo, 'sv': rs['asr'],
                            'd': len(lib.decode(b)) * 1000 // SR})
            rec['sek'] = round(time.time() - t0, 1)
            L.write(json.dumps(rec, ensure_ascii=False) + '\n'); L.flush()
            print(v, k, rec.get('fassung'), rec.get('regeln_alt'), rec['sek'], file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
