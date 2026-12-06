"""Gemeinsame Werkzeuge für die Behebung der Befunde aus dem Audio-Prüfbericht vom 06.12.2026.

- Kokoro laden, Wörter und Sätze genau wie die Pipeline erzeugen, aber mit Zugriff auf das Roh-Audio, die Lautdauern
  und die Schnittstelle (damit eine bestehende Fassung gleich neu erzeugt und nur einmal kodiert werden kann).
- Dauern und F0 des Modells ohne Decoder (schnell), um Kandidaten vorzusortieren.
"""
import io, os, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE))
import ki_aussprache as K, ki_pruefen as P, satz  # noqa: E402
from kokoro import KModel, KPipeline  # noqa: E402

SR = K.SAMPLE_RATE
STEP = K.SAMPLES_PER_STEP
_M = _PIPE = None
_PACKS = {}


def model():
    global _M, _PIPE
    if _M is None:
        _M = KModel(repo_id=K.REPO_ID).eval()
        _PIPE = KPipeline(lang_code='z', repo_id=K.REPO_ID, model=_M)
    return _M


def pack(voice):
    model()
    if voice not in _PACKS:
        _PACKS[voice] = _PIPE.load_voice(voice)
    return _PACKS[voice]


def speed_tensor(full, ps, offset, speed, stretch, initials):
    """wie K.synthesize: Laute von ps (ab offset in full) außer `initials` mit Tempo speed/stretch"""
    if stretch == 1.0:
        return speed
    sp = torch.full((1, len(full) + 2), float(speed))
    for i, ch in enumerate(ps):
        if ch not in initials:
            sp[0, 1 + offset + i] = speed / stretch
    return sp


@torch.no_grad()
def predict(voice, full, speed, f0=False):
    """Dauern (Schritte je Token inkl. Start/Ende) und optional F0 des Modells, ohne Decoder"""
    if not f0:  # Tempo wirkt erst nach dem Prädiktor (Dauer / Tempo): Rohdauern je Lautfolge zwischenspeichern
        key = (voice, full)
        raw = _RAW.get(key)
        if raw is None:
            raw = _raw_dur(voice, full)
            if len(_RAW) > 2000:
                _RAW.clear()
            _RAW[key] = raw
        return torch.round(raw / speed).clamp(min=1).long().squeeze().numpy()
    m = model(); ref_s = pack(voice)[len(full) - 1]
    ids = [m.vocab.get(p) for p in full]
    ids = torch.LongTensor([[0, *[i for i in ids if i is not None], 0]])
    n = ids.shape[-1]; lengths = torch.full((1,), n, dtype=torch.long)
    mask = torch.gt(torch.arange(n).unsqueeze(0) + 1, lengths.unsqueeze(1))
    bert = m.bert(ids, attention_mask=(~mask).int()); d_en = m.bert_encoder(bert).transpose(-1, -2)
    s = ref_s[:, 128:]
    d = m.predictor.text_encoder(d_en, s, lengths, mask)
    x, _ = m.predictor.lstm(d)
    dur = torch.sigmoid(m.predictor.duration_proj(x)).sum(axis=-1) / speed
    pred = torch.round(dur).clamp(min=1).long().squeeze()
    if not f0:
        return pred.numpy()
    idx = torch.repeat_interleave(torch.arange(n), pred)
    aln = torch.zeros((n, idx.shape[0])); aln[idx, torch.arange(idx.shape[0])] = 1
    en = d.transpose(-1, -2) @ aln.unsqueeze(0)
    F0, _ = m.predictor.F0Ntrain(en, s)
    return pred.numpy(), F0.squeeze().numpy()  # F0: 2 Werte je Schritt (12,5 ms)


_RAW = {}


@torch.no_grad()
def _raw_dur(voice, full):
    m = model(); ref_s = pack(voice)[len(full) - 1]
    ids = [m.vocab.get(p) for p in full]
    ids = torch.LongTensor([[0, *[i for i in ids if i is not None], 0]])
    n = ids.shape[-1]; lengths = torch.full((1,), n, dtype=torch.long)
    mask = torch.gt(torch.arange(n).unsqueeze(0) + 1, lengths.unsqueeze(1))
    bert = m.bert(ids, attention_mask=(~mask).int()); d_en = m.bert_encoder(bert).transpose(-1, -2)
    d = m.predictor.text_encoder(d_en, ref_s[:, 128:], lengths, mask)
    x, _ = m.predictor.lstm(d)
    return torch.sigmoid(m.predictor.duration_proj(x)).sum(axis=-1)


@torch.no_grad()
def run(voice, full, speed):
    out = model()(full, pack(voice)[len(full) - 1], speed, return_output=True)
    return out.audio.numpy(), out.pred_dur.numpy()


def onset_cut(audio, ps0, start):
    """Schnitt am Wortanfang wie in K.synthesize / satz.synthesize_sentence"""
    if ps0 in K.VOICELESS:
        return max(0, K.frication_onset(audio, start) - SR // 500)
    a = max(0, start - int(SR * K.PRE_MS / 1000))
    if ps0 in K.STOPS:
        a = K.closure_onset(audio, a)
    return a


def word(voice, ps, lead, speed, stretch=1.0, post=260, nurton=None):
    """Wort genau wie K.synthesize. nurton: None | 'ton' (build_ton: alles außer der letzten Ziffer fest) |
    'alle' (build_mehrsilber: alle Nicht-Ziffern fest). -> dict(seg, audio, dur, a, b, start, end, full)"""
    full = lead + ps + K.TAIL
    ini = K.INITIALS
    if nurton == 'ton' and stretch != 1.0:
        ini = set(ini) | set(ps[:-1])
    elif nurton == 'alle' and stretch != 1.0:
        ini = set(ini) | {ch for ch in ps if not ch.isdigit()}
    sp = speed_tensor(full, ps, len(lead), speed, stretch, ini)
    audio, dur = run(voice, full, sp)
    if len(dur) != len(full) + 2:
        raise ValueError(f'Lautschrift nicht vollständig: {full}')
    start = STEP * (int(dur[: 1 + len(lead)].sum()) - K.OFFSET_STEPS)
    end = STEP * (int(dur[: 1 + len(lead) + len(ps)].sum()) - K.OFFSET_STEPS)
    a = onset_cut(audio, ps[0], start)
    b = min(len(audio), end + int(SR * post / 1000))
    seg = audio[a:b].copy()
    if ps[0] not in K.INITIALS:
        n = min(len(seg), int(SR * K.SOFT_ONSET_MS / 1000))
        seg[:n] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    spans, s0 = [], 0  # Silbengrenzen ab a
    for i, ch in enumerate(ps):
        if ch.isdigit():
            x = STEP * (int(dur[: 1 + len(lead) + s0].sum()) - K.OFFSET_STEPS) - a
            y = STEP * (int(dur[: 1 + len(lead) + i + 1].sum()) - K.OFFSET_STEPS) - a
            spans.append((max(0, x), max(0, y), ps[s0:i + 1])); s0 = i + 1
    return dict(seg=seg, audio=audio, dur=dur, a=a, b=b, start=start, end=end, full=full, lead=lead, ps=ps, spans=spans)


def word_len_estimate(voice, ps, lead, speed, stretch=1.0, post=260, nurton=None):
    """grobe Länge des Schnitts (Samples) nur aus den Dauern"""
    full = lead + ps + K.TAIL
    ini = K.INITIALS
    if nurton == 'ton' and stretch != 1.0:
        ini = set(ini) | set(ps[:-1])
    elif nurton == 'alle' and stretch != 1.0:
        ini = set(ini) | {ch for ch in ps if not ch.isdigit()}
    dur = predict(voice, full, speed_tensor(full, ps, len(lead), speed, stretch, ini))
    start = STEP * (int(dur[: 1 + len(lead)].sum()) - K.OFFSET_STEPS)
    end = STEP * (int(dur[: 1 + len(lead) + len(ps)].sum()) - K.OFFSET_STEPS)
    return end + int(SR * post / 1000) - start


def sentence(voice, spec, speed, lead=True, post_ms=260, pre=None, phon=None):
    """Satz genau wie satz.synthesize_sentence, mit Roh-Audio und Lautdauern.
    pre: eigener Anlauf (Lautschrift) statt K.LEAD; phon: eigene Funktion statt satz.sentence_phonemes"""
    ps, spans = (phon or satz.sentence_phonemes)(spec)
    pre = (pre if pre is not None else K.LEAD) if lead else ''
    full = pre + ps
    audio, dur = run(voice, full, speed)
    cum = np.concatenate([[0], np.cumsum(dur)])
    step = lambda i: max(0, (int(cum[i + 1]) - K.OFFSET_STEPS) * STEP)
    a = 0
    if lead:
        a = onset_cut(audio, ps[0], step(len(pre)))
    cut_end = None
    if post_ms is not None:
        last = len(full.rstrip(' ,.?!:;'))
        cut_end = max(0, step(last) - a) + int(SR * post_ms / 1000)
    return dict(audio=audio, dur=dur, a=a, ps=ps, pre=pre, full=full, spans=spans, step=step, cut_end=cut_end,
                post_ms=post_ms)


def sentence_seg(r, a=None, inserts=()):
    """Schnitt wie satz.synthesize_sentence; a: anderer Anfang (Samples in full); inserts: [(Sample in full, Stille)]
    -> (seg, Wortzeiten in s ab Segmentbeginn)"""
    a0 = r['a'] if a is None else a
    audio, ps, step = r['audio'], r['ps'], r['step']
    seg = audio[a0:].copy()
    if r['pre'] and ps[0] not in K.INITIALS:
        n = min(len(seg), int(SR * K.SOFT_ONSET_MS / 1000))
        seg[:n] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    if r['post_ms'] is not None:
        last = len(r['full'].rstrip(' ,.?!:;'))
        seg = seg[: max(0, step(last) - a0) + int(SR * r['post_ms'] / 1000)].copy()
        n = min(len(seg), int(SR * 0.04)); seg[len(seg) - n:] *= np.linspace(1, 0, n)
    o = len(r['pre'])
    times = [[max(0, step(x + o) - a0), max(0, step(y + o) - a0)] for x, y in r['spans']]
    # Stille einfügen (von hinten nach vorn, damit die Positionen gelten)
    for pos, n in sorted(inserts, reverse=True):
        p = pos - a0
        seg = np.concatenate([seg[:p], np.zeros(n, dtype=seg.dtype), seg[p:]])
        times = [[x + (n if x >= p else 0), y + (n if y > p else 0)] for x, y in times]
    return seg, [(round(x / SR, 3), round(y / SR, 3)) for x, y in times]


def mp3(seg):
    return K.to_mp3(K.tidy(seg.copy()))


def decode(b):
    """wie die Pipeline (libsndfile)"""
    return sf.read(io.BytesIO(b) if isinstance(b, (bytes, bytearray)) else b, dtype='float32')[0]


def same(y, want, thr=0.95):
    return len(y) == len(want) and float(np.corrcoef(y, want)[0, 1]) > thr


def y16(b):
    return P.resample_16k(decode(b), SR)
