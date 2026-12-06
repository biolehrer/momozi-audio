"""Nachvertonung einzelner Abwandlungen (Rückmeldung Gegenprüfung PR #32): je Satz mehrere Sprechfassungen (sprich, nur
fürs Sprechen; '+' verbindet Wörter ohne Wortgrenze, die Wortzeiten bleiben je Wort) × Anlauf × Tempo, bewertet mit
SenseVoice und Whisper large-v3-turbo. Ergebnis: exp/fix_v/ergebnis.jsonl
"""
import io, json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ki_aussprache as K, ki_pruefen as P, satz
from asr import SenseVoice, ASR
from build_sentences import judge, POST_MS
from kokoro import KModel, KPipeline
from transformers.modeling_outputs import BaseModelOutput

OUT = Path(__file__).resolve().parent / 'fix_v'
S = {x['id']: x for x in json.load(open('/home/user/momozi-v2/content/hsk1/sentences.json'))['sentences']}
T = [  # (id, Stimmen, Sprechfassungen)
    ('h1-l14-v24', 'f', ['ni3/di4 di5/ne5 ?', 'ni3/di4 di5/ne5 .', 'ni3/di4 di5/ne5 !']),
    ('h1-l27-v24', 'fm', ['hao4 ran2 , zao3 !', 'hao4 ran2 , zao3 .']),
    ('h1-l14-v26', 'f', ['hao4 ran2/ne5 ? ta1/zai4/jia1/ma5 ?', 'hao4 ran2/ne5 . ta1/zai4/jia1/ma5 ?', 'hao4 ran2/ne5 , ta1/zai4/jia1/ma5 ?']),
    ('h1-l26-v13', 'fm', ['shi2/er4/yue4/er4/shi2/si4/ri4/shi4/xing1 qi1/si4 .', 'shi2+er4/yue4/er4+shi2+si4/ri4/shi4/xing1 qi1/si4 .',
                          'shi2+er4/yue4/er4+shi2+si4+ri4/shi4/xing1 qi1/si4 .']),
    ('h1-l35-v25', 'f', ['wo3/neng2/wen4/nin2/yi2/ge5/wen4 ti2/ma5 ?', 'wo3+neng2/wen4/nin2/yi2/ge5/wen4 ti2/ma5 ?']),
    ('h1-l11-v04', 'f', ['na3 ge5/shi4/ni3/ba4 ba5 ?']),
    ('h1-l31-v17', 'f', ['na3/jian4/yi1 fu5/shi4/xin1/de5 ?', 'na3+jian4/yi1 fu5/shi4/xin1/de5 ?']),
    ('h1-l34-v17', 'm', ['wan3 shang5/wo3/ting1/zhong1 guo2/ge1 .', 'wan3 shang5/wo3/ting1/zhong1 guo2/ge1 !']),
]
SPEEDS = (0.85, 0.8, 0.9, 0.95)
VOICE = {'f': 'zf_001', 'm': 'zm_013'}


def phonemes(spec):
    """wie satz.sentence_phonemes, aber '+' verbindet zwei Wörter ohne Wortgrenze ('/') in der Lautschrift"""
    ps, spans, word, glue = '', [], [], False
    def flush(join=False):
        nonlocal ps, word, glue
        if word:
            if ps and not ps.endswith(' ') and not glue:
                ps += '/'
            p = K.pinyin_to_phonemes(' '.join(word), sandhi=False)
            spans.append((len(ps), len(ps) + len(p))); ps += p; word = []
        glue = join
    for part in spec.replace('/', ' / ').replace('+', ' + ').split():
        if part in satz.PUNCT: flush(); ps += satz.PUNCT[part] + ' '
        elif part == '/': flush()
        elif part == '+': flush(True)
        else: word.append(part)
    flush()
    return ps.strip(), spans


def main():
    model = KModel(repo_id=K.REPO_ID).eval()
    packs = {v: KPipeline(lang_code='z', repo_id=K.REPO_ID, model=model).load_voice(n) for v, n in VOICE.items()}
    sv = SenseVoice(); wh = ASR(batch=1)
    def whisper(y16, want):
        feats = wh.proc.feature_extractor([y16], sampling_rate=16000, return_tensors='pt').input_features
        with torch.no_grad():
            enc = wh.model.model.encoder(feats).last_hidden_state
            gen = wh.model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=enc), language='zh', task='transcribe', max_new_tokens=60, num_beams=1, do_sample=False)
        t = wh.tok.batch_decode(gen, skip_special_tokens=True)[0].strip()
        return t, wh.score(enc, [want])[0], wh.score(enc, [t or ' '])[0]
    def hear(y, zh):
        y16 = P.resample_16k(y, K.SAMPLE_RATE)
        r = sv.rec.create_stream(); r.accept_waveform(16000, y16); sv.rec.decode_stream(r)
        hs = re.sub(r'[^一-鿿]', '', r.result.text)
        want = re.sub(r'[^一-鿿]', '', zh)
        tw, lw, lt = whisper(y16, want)
        hw = re.sub(r'[^一-鿿]', '', tw)
        return {'sv': hs, 'svj': judge(hs, zh), 'wh': tw, 'whj': judge(hw, zh), 'lp': round(lw, 2), 'delta': round(lt - lw, 2)}
    res = open(OUT / 'ergebnis.jsonl', 'w', encoding='utf8')
    orig_satz = satz.sentence_phonemes
    for sid, voices, specs in T:
        s = S[sid]
        for v in voices:
            # jetzige Fassung als Maßstab
            cur = next(Path('/home/user/tts').glob(f'out_v_{v}[01]/sentences/{sid}.mp3'))
            y = sf.read(cur, dtype='float32')[0]
            rec = {'id': sid, 'v': v, 'k': 'jetzt', **hear(y, s['zh'])}; res.write(json.dumps(rec, ensure_ascii=False) + '\n'); res.flush()
            print(rec, flush=True)
            n = 0
            for spec in specs:
                satz.sentence_phonemes = phonemes
                for lead in (True, False):
                    for sp in SPEEDS:
                        audio, t = satz.synthesize_sentence(model, packs[v], spec, sp, lead, POST_MS)
                        b = K.to_mp3(K.tidy(audio.copy())); y = sf.read(io.BytesIO(b), dtype='float32')[0]
                        k = f'{n:02d}'; n += 1
                        (OUT / f'{sid}-{v}-{k}.mp3').write_bytes(b)
                        rec = {'id': sid, 'v': v, 'k': k, 'spec': spec, 'lead': lead, 'sp': sp, 'd': len(y) * 1000 // K.SAMPLE_RATE,
                               't': [[int((x + 0.1) * 1000), int((z + 0.1) * 1000)] for x, z in t], **hear(y, s['zh'])}
                        res.write(json.dumps(rec, ensure_ascii=False) + '\n'); res.flush()
                        print(sid, v, k, spec, lead, sp, rec['sv'], rec['wh'], rec['lp'], flush=True)
            satz.sentence_phonemes = orig_satz


if __name__ == '__main__':
    main()
