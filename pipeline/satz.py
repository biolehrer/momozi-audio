"""Ganze Sätze mit Kokoro aus geprüftem Pinyin sprechen.

Eingabe: Satz als Zahlen-Pinyin mit gesprochenen Tönen, Wörter durch Leerzeichen-getrennte Silben und „/“ zwischen Wörtern,
Satzzeichen , . ? ! : ; als eigene Teile, z. B. "ni2 hao3 , wo3/jiao4/ma3 ke4 ."
Die Töne stehen so, wie gesprochen wird (3.-Ton-Sandhi über Wortgrenzen, 一/不, neutrale Töne sind in den Satzdaten
von Hand festgelegt und geprüft). Die Satzdaten enthalten den Sandhi vollständig (auch innerhalb von Wörtern); hier wird nichts mehr angepasst.
Kokoro liefert die Dauer jedes Lauts; daraus entstehen Wortgrenzen (für Hervorhebung beim Abspielen und die silbenweise Prüfung).
"""
import numpy as np
import ki_aussprache as K

PUNCT = {',': ',', '.': '.', '?': '?', '!': '!', ':': ':', ';': ';', '：': ':', '；': ';', '，': ',', '。': '.', '？': '?', '！': '!'}


def sentence_phonemes(spec: str):
    """-> (Lautschrift, [(Start-Index, Ende-Index) je Wort in der Lautschrift])"""
    # Wörter: Teile zwischen „/“ und Satzzeichen
    ps, spans, word = '', [], []
    def flush():
        nonlocal ps, word
        if word:
            if ps and not ps.endswith(' '):
                ps += '/'
            p = K.pinyin_to_phonemes(' '.join(word), sandhi=False)
            spans.append((len(ps), len(ps) + len(p)))
            ps += p
            word = []
    for part in spec.replace('/', ' / ').split():
        if part in PUNCT:
            flush(); ps += PUNCT[part] + ' '
        elif part == '/':
            flush()
        else:
            word.append(part)
    flush()
    return ps.strip(), spans


def synthesize_sentence(model, pack, spec: str, speed=0.9, lead=True, post_ms=None):
    """-> (Audio, Wortzeiten in Sekunden [(von, bis)])

    lead: wie bei den Wörtern ein Komma als Anlauf davor sprechen lassen und genau am ersten Laut schneiden.
    Ohne Anlauf setzt Kokoro oft einen stimmhaften Vorlaut vor kurze Sätze (gehört als 一/你/不 …)."""
    ps, spans = sentence_phonemes(spec)
    pre = K.LEAD if lead else ''
    full = pre + ps
    out = model(full, pack[len(full) - 1], speed, return_output=True)
    audio, dur = out.audio.numpy(), out.pred_dur.numpy()
    cum = np.concatenate([[0], np.cumsum(dur)])  # cum[i] = Schritte vor Laut i (Index 0 = Start-Token)
    step = lambda i: max(0, (int(cum[i + 1]) - K.OFFSET_STEPS) * K.SAMPLES_PER_STEP)  # Sample am Anfang von Laut i in full
    a = 0
    if lead:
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
    if post_ms is not None:  # nach dem letzten Laut (vor dem Schlusszeichen) abschneiden: kein Nachhauchen
        last = len(full.rstrip(' ,.?!:;'))
        audio = audio[: max(0, step(last) - a) + int(K.SAMPLE_RATE * post_ms / 1000)].copy()
        n = min(len(audio), int(K.SAMPLE_RATE * 0.04)); audio[len(audio) - n:] *= np.linspace(1, 0, n)
    t = lambda i: max(0, (step(i) - a) / K.SAMPLE_RATE)
    o = len(pre)
    return audio, [(round(t(x + o), 3), round(t(y + o), 3)) for x, y in spans]
