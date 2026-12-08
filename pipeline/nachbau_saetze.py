"""Lernsätze nachbauen, die build_sentences.py in einer Stimme nicht durch die Spracherkennung bekommt.

  .venv/bin/python nachbau_saetze.py nachbau_m.json out_nachbau_m
  .venv/bin/python build_index_m.py --out <leer> --repo ../momozi-audio --saetze out_nachbau_m

Je Satz Einstellungen in Vorzugsreihenfolge: [spoken, Vorsatz, Nachsatz, Anlauf, Tempo, Ausklang ms]. Silben und Töne
bleiben die des Lehrplans; die Wortgruppen dürfen anders zusammengefasst sein (舒丽娜 als ein Wort), die Wortzeiten in
sentences.jsonl gelten trotzdem für die Wortgruppen des Lehrplans.
Vorsatz: ein kurzer Satz davor (他问，), der am ersten Laut des Lernsatzes abgeschnitten wird, wie der Trägersatz „念 …“
bei den Wörtern. Kurze Sätze ohne Vorsatz spricht zm_013 oft mit falschem Ton (哪些 wie 那些, 保罗 wie 报罗, 八岁 wie 把碎);
mit Vorsatz hörte SenseVoice sie in allen Tempi richtig (08.12.2026).
Jede Einstellung bis zu TRIES Mal (Kokoro ist nicht ganz deterministisch); die erste genau gehörte Fassung gilt, sonst
die erste gleich klingende. Lange Stille vorn wird wie in trim_vorn.py auf 50 ms gekürzt, Stille am Ende verlustfrei
(befund/mp3trim.py), Wortzeiten in Abspielzeit wie in befund/build_befund.py.
"""
import io, json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf
import ki_aussprache as K, ki_pruefen as P, satz
from asr import SenseVoice
from build_sentences import judge
from kokoro import KModel, KPipeline
sys.path.insert(0, str(Path(__file__).resolve().parent / 'befund'))
import mp3trim, post as befund_post  # noqa: E402

SHIFT_MS = round(befund_post.DELAY * 1000 / K.SAMPLE_RATE)  # MP3 ohne LAME-Kopf beginnt 46 ms später
KEEP = 0.05  # Stille vor dem ersten Laut (wie trim_vorn.py, Gegenprüfung PR #32)


def onset(y, sr=K.SAMPLE_RATE):
    """erste Stelle, an der die Stimme beginnt (10-ms-Rahmen über −40 dB zum Spitzenwert)"""
    f = sr // 100; n = len(y) // f
    e = np.sqrt(np.mean(y[: n * f].reshape(n, f) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(e / e.max())
    return int(np.argmax(db > -40)) * f


def trimmed(audio, t):
    """lange Stille vorn auf KEEP kürzen, Wortzeiten mitschieben"""
    cut = max(0, onset(audio) - int(KEEP * K.SAMPLE_RATE)); sh = cut / K.SAMPLE_RATE
    return audio[cut:].copy(), [(round(x - sh, 3), round(z - sh, 3)) for x, z in t], int(sh * 1000)

SEP = set('/ ,.?!:;')  # Trenner in der Kokoro-Lautschrift


def content_idx(ps):
    return [i for i, c in enumerate(ps) if c not in SEP]


def synth(model, pack, spec, orig, speed, lead, post_ms, head='', tail=''):
    ps0, spans0 = satz.sentence_phonemes(orig)
    ps, _ = satz.sentence_phonemes(spec)
    assert [ps0[i] for i in content_idx(ps0)] == [ps[i] for i in content_idx(ps)], spec
    pre = (satz.sentence_phonemes(head)[0] + ' ') if head else (K.LEAD if lead else '')
    body = ps
    if tail:
        body = ps.rstrip(' ,.?!:;') + ', ' + satz.sentence_phonemes(tail)[0]
    full = pre + body
    out = model(full, pack[len(full) - 1], speed, return_output=True)
    audio, dur = out.audio.numpy(), out.pred_dur.numpy()
    cum = np.concatenate([[0], np.cumsum(dur)])
    step = lambda i: max(0, (int(cum[i + 1]) - K.OFFSET_STEPS) * K.SAMPLES_PER_STEP)
    a = 0
    if pre:
        start = step(len(pre))
        if ps[0] in K.VOICELESS:
            a = max(0, K.frication_onset(audio, start) - K.SAMPLE_RATE // 500)
        else:
            a = max(0, start - int(K.SAMPLE_RATE * K.PRE_MS / 1000))
            if ps[0] in K.STOPS:
                a = K.closure_onset(audio, a)
        audio = audio[a:].copy()
        if ps[0] not in K.INITIALS:
            n = min(len(audio), int(K.SAMPLE_RATE * K.SOFT_ONSET_MS / 1000))
            audio[:n] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    last = len(pre) + len(ps.rstrip(' ,.?!:;'))
    audio = audio[: max(0, step(last) - a) + int(K.SAMPLE_RATE * post_ms / 1000)].copy()
    n = min(len(audio), int(K.SAMPLE_RATE * 0.04)); audio[len(audio) - n:] *= np.linspace(1, 0, n)
    ci0, ci = content_idx(ps0), content_idx(ps)
    to_v = lambda i: ci[ci0.index(i)] if i < len(ps0) and i in ci0 else None
    t = lambda i: max(0, (step(i) - a) / K.SAMPLE_RATE)
    sp = []
    for x, y in spans0:  # Wortgruppe x..y (y exklusiv) -> Index in der Variante
        vx = to_v(x); vy = to_v(y - 1) + 1
        sp.append((round(t(vx + len(pre)), 3), round(t(vy + len(pre)), 3)))
    return audio, sp


PLAN = json.load(open(sys.argv[1], encoding='utf8')); out = Path(sys.argv[2]); (out / 'sentences').mkdir(parents=True, exist_ok=True)
TRIES = 6
VOICE = 'zm_013'  # Männerstimme; die Hauptstimme zf_001 bekam alle Sätze schon mit build_sentences.py
model = KModel(repo_id=K.REPO_ID).eval(); pack = KPipeline(lang_code='z', repo_id=K.REPO_ID, model=model).load_voice(VOICE)
sv = SenseVoice(); log = out / 'sentences.jsonl'
have = {json.loads(l)['id']: json.loads(l) for l in open(log, encoding='utf8')} if log.exists() else {}
for sid, v in PLAN.items():
    if sid in have: continue
    best = None
    for spec, head, tail, lead, sp, post in v['plan']:
        for rep in range(TRIES):
            audio, t = synth(model, pack, spec, v['p'], sp, lead, post, head, tail)
            audio, t, sh = trimmed(audio, t)
            b = K.to_mp3(K.tidy(audio.copy())); y = sf.read(io.BytesIO(b), dtype='float32')[0]
            r = sv.rec.create_stream(); r.accept_waveform(16000, P.resample_16k(y, K.SAMPLE_RATE)); sv.rec.decode_stream(r)
            heard = re.sub(r'[^一-鿿]', '', r.result.text); sc = judge(heard, v['zh'])
            cand = (sc, b, y, t, heard, dict(spec=spec, head=head, tail=tail, lead=lead, sp=sp, post=post, rep=rep, gekuerzt_ms=sh))
            if best is None or sc > best[0]: best = cand
            if sc == 2: break
        if best[0] == 2: break
    sc, b, y, t, heard, how = best
    # wie alle Dateien seit dem Prüfbericht 06.12.2026: Stille am Ende verlustfrei kürzen, Wortzeiten in Abspielzeit
    b = mp3trim.trim(b, 0.1)[0]; y = sf.read(io.BytesIO(b), dtype='float32')[0]
    t = [[int((x + 0.1) * 1000) + SHIFT_MS, int((z + 0.1) * 1000) + SHIFT_MS] for x, z in t]
    t[-1][1] = max(t[-1][0] + 50, min(t[-1][1], befund_post.audible_end(y) * 1000 // K.SAMPLE_RATE + 30))
    f = f'sentences/{sid}.mp3'; (out / f).write_bytes(b)
    rec = {'id': sid, 'f': f, 'p': v['p'], 'd': len(y) * 1000 // K.SAMPLE_RATE, 't': t, 'ok': sc > 0, 'gehoert': heard, 'score': sc, **how}
    have[sid] = rec
    with open(log, 'w', encoding='utf8') as L:
        L.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in have.values())
    print(sid, sc, heard, how, flush=True)
