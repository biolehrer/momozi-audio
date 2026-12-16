"""Wie deutlich ist jeder Anlaut zu hören? Lautmodell wav2vec2-xlsr-53-espeak-cv-ft (CTC) plus Rauschdauer.

Je Silbe mit Anlaut:
- d: CTC-Verlust ohne den Anlaut minus mit Anlaut (groß = das Modell braucht den Anlaut, um die Aufnahme zu erklären;
  ≤ 1 = es hört ihn kaum). Für behauchte Anlaute (q, c, ch, p, t, k) kennt das Modell die Zeichen kaum, dort zählt fd.
- p: höchste Wahrscheinlichkeit des Anlauts um seine Stelle in der Ausrichtung.
- fd, fh: Dauer (ms) des stimmlosen Rauschens (2,5–8 kHz über 60–400 Hz) um die Anlautstelle und sein Pegel (dB) zum
  lautesten Vokal. Ein x oder s dauert in sorgfältiger Sprache meist 80–150 ms.

    THREADS=2 python anlaut_mass.py <liste.json> <aus.jsonl>
liste.json: [{"id", "f": <mp3/wav>, "p": <Pinyin mit Tonziffern, / und Satzzeichen erlaubt>}]; fortsetzbar.
"""
import json, re, sys, io, subprocess, os
import numpy as np, torch, soundfile as sf
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor
from huggingface_hub import hf_hub_download
torch.set_num_threads(int(os.environ.get('THREADS', '4')))
M = 'facebook/wav2vec2-xlsr-53-espeak-cv-ft'
proc = Wav2Vec2FeatureExtractor.from_pretrained(M)
V = {i: t for t, i in json.load(open(hf_hub_download(M, 'vocab.json'))).items()}; T = {t: i for i, t in V.items()}
model = Wav2Vec2ForCTC.from_pretrained(M).eval()
INI = [('zh','ts.'),('ch','ts.h'),('sh','s.'),('b','p'),('p','pʰ'),('m','m'),('f','f'),('d','t'),('t','tʰ'),('n','n'),('l','l'),('g','k'),('k','kʰ'),('h','x'),('j','tɕ'),('q','tɕh'),('x','ɕ'),('r','ɻ'),('z','ts'),('c','tsh'),('s','s')]
FIN = {'a':'a','ai':'aɪ','ao':'aʊ','an':'a n','ang':'a ŋ','o':'o','ou':'oʊ','ong':'ʊ ŋ','e':'ə','ei':'eɪ','en':'ə n','eng':'ə ŋ','er':'ɚ','i':'i','ia':'j a','iao':'j aʊ','ian':'j ɛ n','iang':'j a ŋ','ie':'j ɛ','in':'i n','ing':'i ŋ','iong':'j ʊ ŋ','iu':'j oʊ','u':'u','ua':'w a','uai':'w aɪ','uan':'w a n','uang':'w a ŋ','ui':'w eɪ','un':'w ə n','uo':'w o','v':'y','ve':'y ɛ','van':'y ɛ n','vn':'y n','ue':'y ɛ','ng':'ŋ','m':'m','n':'n','ê':'ɛ','iou':'j oʊ','uei':'w eɪ','uen':'w ə n','ueng':'w ə ŋ','io':'j o'}
def syl(s):
    """-> (Anlaut-Kürzel pinyin oder '', [Phone])"""
    s = re.sub(r'\d', '', s).replace('ü', 'v')
    if s in ('r', 'er'): return '', ['ɚ']
    ini, a = [], ''
    if s.startswith('y'):
        s = s[1:]
        if s.startswith('u'): s = 'v' + s[1:]
        elif not s.startswith('i'): s = 'i' + s
    elif s.startswith('w'):
        s = s[1:]
        if not s.startswith('u'): s = 'u' + s
    else:
        for p, b in INI:
            if s.startswith(p) and len(s) > len(p): ini = [b]; a = p; s = s[len(p):]; break
        if ini and ini[0] in ('tɕ', 'tɕh', 'ɕ') and s.startswith('u'): s = 'v' + s[1:]
    if s == 'i' and ini and ini[0] in ('ts.', 'ts.h', 's.', 'ɻ', 'ts', 'tsh', 's'): return a, ini + ['ɨ']
    return a, ini + FIN[s].split()
def load16(f):
    b = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', f, '-f', 'wav', '-ac', '1', '-ar', '16000', '-'], capture_output=True).stdout
    return sf.read(io.BytesIO(b), dtype='float32')[0]
ctc = torch.nn.CTCLoss(blank=T['<pad>'], reduction='sum', zero_infinity=True)
def loss(lp, seq):
    return float(ctc(lp, torch.tensor([seq]), torch.tensor([lp.shape[0]]), torch.tensor([len(seq)])))
def align(lpn, seq):
    """CTC-Viterbi: Start- und Endrahmen je Token."""
    B = T['<pad>']; ext = [B]
    for s in seq: ext += [s, B]
    S, N = len(ext), lpn.shape[0]
    D = np.full((N, S), -np.inf); bp = np.zeros((N, S), dtype=np.int8)
    D[0, 0] = lpn[0, ext[0]]; D[0, 1] = lpn[0, ext[1]]
    for t in range(1, N):
        for s in range(S):
            c = [D[t-1, s], D[t-1, s-1] if s > 0 else -np.inf, D[t-1, s-2] if s > 1 and ext[s] != B and ext[s] != ext[s-2] else -np.inf]
            k = int(np.argmax(c)); D[t, s] = c[k] + lpn[t, ext[s]]; bp[t, s] = k
    s = S-1 if D[-1, S-1] >= D[-1, S-2] else S-2
    path = [0]*N
    for t in range(N-1, -1, -1):
        path[t] = s; s -= int(bp[t, s])
    span = {}
    for t, s in enumerate(path):
        if s % 2 == 1: i = s//2; span.setdefault(i, [t, t]); span[i][1] = t
    return span
HOP, WIN = 80, 256
def frik(x, t):
    """Dauer (ms) des stimmlosen Rauschens um die Anlautspitze t (s) und dessen Pegel (dB) relativ zum lautesten Vokal."""
    n = (len(x) - WIN)//HOP
    if n < 5: return 0, None
    fr = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n] * np.hanning(WIN)
    S = np.abs(np.fft.rfft(fr, axis=1))**2; fq = np.fft.rfftfreq(WIN, 1/16000)
    lo = 10*np.log10(S[:, (fq>60)&(fq<400)].sum(1)+1e-12); hi = 10*np.log10(S[:, (fq>2500)&(fq<8000)].sum(1)+1e-12)
    ok = (hi - lo > 3) & (hi > lo.max() - 35)
    c = int(t*16000/HOP)
    cand = [i for i in range(max(0, c-16), min(n, c+16)) if ok[i]]
    if not cand: return 0, None
    i0 = min(cand, key=lambda i: abs(i-c)); a = b = i0
    while a > 0 and (ok[a-1] or (a > 1 and ok[a-2])): a -= 1
    while b+1 < n and (ok[b+1] or (b+2 < n and ok[b+2])): b += 1
    return (b-a+1)*HOP*1000//16000, round(float(hi[a:b+1].max() - lo.max()), 1)
def tokens(p):
    return [x for x in re.sub(r'[^a-zü0-9 ]', ' ', p.replace('/', ' ').lower()).split() if re.search(r'[1-5]$', x)]
def messe(f, p):
    x = load16(f)
    iv = proc(x, sampling_rate=16000, return_tensors='pt').input_values
    with torch.no_grad(): lg = model(iv).logits[0]
    lp = torch.log_softmax(lg, -1); lpn = lp.numpy(); lpu = lp.unsqueeze(1)
    sy = tokens(p); parts = [syl(s) for s in sy]
    seq, owner = [], []
    for i, (a, ph) in enumerate(parts):
        for j, t in enumerate(ph): seq.append(T[t]); owner.append((i, j))
    base = loss(lpu, seq); span = align(lpn, seq)
    out = []
    for i, (a, ph) in enumerate(parts):
        if not a: continue
        k = owner.index((i, 0)); s2 = seq[:k] + seq[k+1:]
        d = loss(lpu, s2) - base
        st, en = span.get(k, [0, 0]); en2 = span.get(k+1, [en, en])[1]
        pmax = float(np.exp(lpn[max(0, st-3):en2+1, seq[k]].max()))
        fd, fh = frik(x, st*0.02)
        out.append({'i': i, 's': sy[i], 'a': a, 'd': round(d, 1), 'p': round(pmax, 2), 'ms': [st*20, (en+1)*20], 'fd': fd, 'fh': fh})
    return out, round(base, 1), len(x)/16000
if __name__ == '__main__':
    liste = json.load(open(sys.argv[1])); aus = sys.argv[2]
    fertig = set()
    if os.path.exists(aus):
        for l in open(aus): fertig.add(json.loads(l)['id'])
    with open(aus, 'a') as fo:
        for e in liste:
            if e['id'] in fertig: continue
            try:
                r, b, d = messe(e['f'], e['p'])
            except Exception as ex:
                print('FEHLER', e['id'], repr(ex), file=sys.stderr); continue
            fo.write(json.dumps({'id': e['id'], 'base': b, 'dur': round(d, 2), 'syl': r}, ensure_ascii=False) + '\n'); fo.flush()
