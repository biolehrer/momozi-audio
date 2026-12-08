"""Satz-Audios aus den Lehrplan-Sätzen erzeugen: je Satz eine komplett gesprochene Datei aus dem geprüften spoken-Pinyin.

  .venv/bin/python build_sentences.py --voice zf_001 --out out content/hsk1/sentences.json [...]
Neu erzeugt wird nur, was fehlt oder dessen spoken-String sich geändert hat. Jeder Satz wird nach der MP3-Kodierung
von der Spracherkennung abgehört (Zeichenfolge muss stimmen); Sätze, die nicht stimmen, werden in Varianten
(Tempo) neu erzeugt, sonst in out/sentences-kontrolle.tsv gelistet.
Ergebnis: out/sentences/<id>.mp3 und out/sentences.jsonl (id, f, p, d, t)
"""
import argparse, io, json, re, sys
from pathlib import Path
import soundfile as sf
import ki_aussprache as K, ki_pruefen as P, satz
from asr import SenseVoice
from kokoro import KModel, KPipeline

# Tempo 0,85 zuerst (Bio 29.11.2026: etwas ruhiger klingt natürlicher); Schnitt 260 ms nach dem letzten Laut.
# Keine Dehnung der Schlusssilbe: sie erzeugt ein hörbares Nachhauchen (als 我/了/哦 erkannt).
SPEEDS = (0.85, 0.8, 0.9, 0.95)
POST_MS = 260
VARIANTS = [(True, sp) for sp in SPEEDS] + [(False, sp) for sp in SPEEDS]  # (Anlauf, Tempo)
FILLERS = '啊哦呀呃嗯'  # hängt die Erkennung gern ans Satzende an


def tones(text):
    """Zeichen -> Silben mit Tönen; Gleichklänge (他/她, 那儿/哪儿 bleiben verschieden) zählen als gleich, Erhua-儿 fällt weg."""
    from pypinyin import lazy_pinyin, Style
    t = re.sub(r'[^一-鿿]', '', text).replace('儿', '')
    # 一 und 不 tragen geschrieben keinen Ton: pypinyin rät ihn aus dem Zusammenhang (时一月 yi2, 十一月 yi1)
    return [{'一': 'yi', '不': 'bu'}.get(c, p) for c, p in zip(t, lazy_pinyin(t, style=Style.TONE3, neutral_tone_with_five=True))]


def judge(heard, zh):
    """2 = genau gehört, 1 = gleich klingend (Töne stimmen), 0 = abweichend"""
    want = re.sub(r'[^一-鿿]', '', zh)
    if heard == want:
        return 2
    h = heard.rstrip(FILLERS) if not want.endswith(tuple(FILLERS)) else heard
    return 1 if tones(h) == tones(want) else 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--voice', default='zf_001'); ap.add_argument('--out', default='out')
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--alle', action='store_true', help='alle Sätze neu erzeugen')
    ap.add_argument('--kontrolle', action='store_true', help='nur die Sätze neu erzeugen, die zur Kontrolle stehen')
    a = ap.parse_args(); out = Path(a.out); (out / 'sentences').mkdir(parents=True, exist_ok=True)
    log = out / 'sentences.jsonl'
    have = {}
    if log.exists():
        for l in open(log, encoding='utf8'):
            s = json.loads(l); have[s['id']] = s
    sents = [s for f in a.files for s in json.load(open(f, encoding='utf8'))['sentences']]
    si, sn = map(int, a.shard.split('/')); sents = [s for j, s in enumerate(sents) if j % sn == si]
    if sn > 1:
        import torch; torch.set_num_threads(1)
    todo = [s for s in sents if a.alle and not have.get(s['id'], {}).get('neu') or have.get(s['id'], {}).get('p') != s['spoken'] or (a.kontrolle and not have[s['id']]['ok'])]
    model = KModel(repo_id=K.REPO_ID).eval(); pack = KPipeline(lang_code='z', repo_id=K.REPO_ID, model=model).load_voice(a.voice)
    sv = SenseVoice(); bad = []
    for s in todo:
        best = None
        for lead, sp in VARIANTS:
            audio, t = satz.synthesize_sentence(model, pack, s['spoken'], sp, lead, POST_MS)
            pad = 0.1  # tidy() setzt 100 ms Stille vorn an
            b = K.to_mp3(K.tidy(audio.copy()))
            y = sf.read(io.BytesIO(b), dtype='float32')[0]
            r = sv.rec.create_stream(); r.accept_waveform(16000, P.resample_16k(y, K.SAMPLE_RATE)); sv.rec.decode_stream(r)
            heard = re.sub(r'[^一-鿿]', '', r.result.text)
            cand = (judge(heard, s['zh']), b, y, t, heard)
            if best is None or cand[0] > best[0]:
                best = cand
            if cand[0] == 2:
                break
        score, b, y, t, heard = best; ok = score > 0
        f = f'sentences/{s["id"]}.mp3'; (out / f).write_bytes(b)
        rec = {'id': s['id'], 'f': f, 'p': s['spoken'], 'd': len(y) * 1000 // K.SAMPLE_RATE,
               't': [[int((x + pad) * 1000), int((z + pad) * 1000)] for x, z in t], 'ok': ok, 'gehoert': heard, 'neu': a.alle}
        have[s['id']] = rec
        with open(log, 'w', encoding='utf8') as L:  # nach jedem Satz sichern (fortsetzbar)
            L.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in have.values())
        if not ok:
            bad.append(rec)
        print(f"{s['id']} {'ok' if ok else '?? ' + heard}", file=sys.stderr, flush=True)
    with open(log, 'w', encoding='utf8') as L:
        for r in have.values():
            L.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(out / 'sentences-kontrolle.tsv', 'w', encoding='utf8') as f:
        f.write('id\tspoken\tgehoert\n'); f.writelines(f"{r['id']}\t{r['p']}\t{r['gehoert']}\n" for r in have.values() if not r['ok'])
    print(f'{len(todo)} Sätze erzeugt, {len(bad)} zur Kontrolle', file=sys.stderr)


if __name__ == '__main__':
    main()
