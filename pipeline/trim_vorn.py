"""Lange Stille vorn kürzen (Gegenprüfung PR #32): Satz mit derselben Fassung neu erzeugen (gefunden über gleiche
MP3-Bytes), vor dem ersten Laut auf 50 ms kürzen, dann wie üblich tidy (+100 ms) und einmal kodieren; t und d
verschoben. Ergebnis: out_trim_<v>/sentences.jsonl
"""
import io, json, re, sys, shutil
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import ki_aussprache as K, ki_pruefen as P, satz
from asr import SenseVoice
from build_sentences import judge, POST_MS, VARIANTS
from kokoro import KModel, KPipeline
import fix_v

TSV = '/mnt/project-files/audio-v2/abwandlungen/lange-stille-vorn.tsv'
S = {x['id']: x for x in json.load(open('/home/user/momozi-v2/content/hsk1/sentences.json'))['sentences']}
CHOSEN = {(j['id'], v): j for v in 'fm' for j in map(json.loads, open(f'out_fix_{v}/sentences.jsonl'))}
KEEP = 0.05
ORIG = satz.sentence_phonemes


def onset(y, sr=K.SAMPLE_RATE):
    """erste Stelle, an der die Stimme beginnt (10-ms-Rahmen über −40 dB zum Spitzenwert)"""
    f = sr // 100; n = len(y) // f
    e = np.sqrt(np.mean(y[: n * f].reshape(n, f) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(e / e.max())
    return int(np.argmax(db > -40)) * f


def main():
    model = KModel(repo_id=K.REPO_ID).eval()
    packs = {v: KPipeline(lang_code='z', repo_id=K.REPO_ID, model=model).load_voice(n) for v, n in fix_v.VOICE.items()}
    sv = SenseVoice()
    rows = [l.rstrip('\n').split('\t') for l in open(TSV)][1:]
    for v in 'fm':
        (Path(f'out_trim_{v}') / 'sentences').mkdir(parents=True, exist_ok=True)
    logs = {v: open(f'out_trim_{v}/sentences.jsonl', 'w', encoding='utf8') for v in 'fm'}
    for sid, v, *_ in rows:
        s = S[sid]
        if (sid, v) in CHOSEN:
            cur = Path(f'out_fix_{v}') / CHOSEN[(sid, v)]['f']
            k = next(j for j in map(json.loads, open('exp/fix_v/ergebnis.jsonl')) if j['id'] == sid and j['v'] == v and j['k'] != 'jetzt' and Path(f'exp/fix_v/{sid}-{v}-{j["k"]}.mp3').read_bytes() == cur.read_bytes())
            cands = [(k['spec'], k['lead'], k['sp'], True)]
        else:
            cur = next(Path('.').glob(f'out_v_{v}[01]/sentences/{sid}.mp3'))
            cands = [(s['spoken'], lead, sp, False) for lead, sp in VARIANTS]
        want = sf.read(cur, dtype='float32')[0]; hit = None
        for spec, lead, sp, plus in cands:
            satz.sentence_phonemes = fix_v.phonemes if plus else ORIG  # '+' verbindet Wörter nur in Fix-Fassungen
            audio, t = satz.synthesize_sentence(model, packs[v], spec, sp, lead, POST_MS)
            y = sf.read(io.BytesIO(K.to_mp3(K.tidy(audio.copy()))), dtype='float32')[0]
            # gleiche Fassung: gleich lang und fast gleicher Verlauf (bitgleich wird es mit anderer Thread-Zahl nicht)
            if len(y) == len(want) and np.corrcoef(y, want)[0, 1] > 0.95:
                hit = (audio, t, spec, lead, sp); break
        if not hit:
            print(sid, v, 'KEINE GLEICHE FASSUNG', file=sys.stderr, flush=True); continue
        audio, t, spec, lead, sp = hit
        cut = max(0, onset(audio) - int(KEEP * K.SAMPLE_RATE))
        b = K.to_mp3(K.tidy(audio[cut:].copy())); y = sf.read(io.BytesIO(b), dtype='float32')[0]
        r = sv.rec.create_stream(); r.accept_waveform(16000, P.resample_16k(y, K.SAMPLE_RATE)); sv.rec.decode_stream(r)
        heard = re.sub(r'[^一-鿿]', '', r.result.text)
        sh = cut / K.SAMPLE_RATE
        tt = [[int((x - sh + 0.1) * 1000), int((z - sh + 0.1) * 1000)] for x, z in t]
        f = f'sentences/{sid}.mp3'; (Path(f'out_trim_{v}') / f).write_bytes(b)
        rec = {'id': sid, 'f': f, 'p': s['spoken'], 'd': len(y) * 1000 // K.SAMPLE_RATE, 't': tt, 'ok': judge(heard, s['zh']) > 0,
               'gehoert': heard, 'gekuerzt_ms': int(sh * 1000), 'lead': lead, 'sp': sp}
        logs[v].write(json.dumps(rec, ensure_ascii=False) + '\n'); logs[v].flush()
        print(sid, v, 'gekürzt', int(sh * 1000), 'ms, t0', tt[0][0], heard, file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
