"""Ist der Nasal am Wortende (-n, -ng) zu hören? Lautmodell wav2vec2-xlsr-53-espeak-cv-ft (CTC).

Qwen lässt am Ende einer Äußerung den Nasal manchmal ganz weg (医院 klang wie „yīyuè“). Die Spracherkennung
merkt das nicht, weil sie das Wort aus dem Zusammenhang errät. Je Aufnahme, bezogen auf den letzten Laut:
- d: CTC-Verlust ohne Nasal minus mit dem besser passenden Nasal (n oder ng; ≤ 0 = das Modell braucht ihn nicht, er fehlt).
  -ong schreibt das Modell meist als ein Zeichen (onɡ5), dort zählt der Vergleich mit o/u ohne Nasal.
- p: höchste Wahrscheinlichkeit eines Nasals (n, ng, onɡ…) ab dem Vokal davor.
- dx: Verlust mit dem anderen Nasal minus mit dem richtigen (< 0 = klingt eher nach -in statt -ing usw.; nur zur Info).
- g: was das Modell ohne Vorgabe hört (Greedy-Ausgabe).
Als fehlend gilt p < 0,5 und d < 1 (bei -ong nur, wenn g auch nicht auf onɡ/ŋ endet).

    THREADS=2 python auslaut_mass.py <liste.json> <aus.jsonl>
    python auslaut_mass.py --ergebnis <ordner>/ergebnis.jsonl --auftrag <auftrag.json> <aus.jsonl>
liste.json: [{"id", "f": <mp3/wav>, "p": <Pinyin mit Tonziffern, / und Satzzeichen erlaubt>}]; mit --ergebnis werden
alle Aufnahmen eines produktion.py-Laufs gemessen (id = "<stimme>:<k>"). Gemessen wird nur, was auf -n/-ng endet;
fortsetzbar.
"""
import json, os, re, sys
import numpy as np, torch
import anlaut_mass as A

NASAL = ('n', 'ŋ')
ONG = ('onɡ5', 'onɡɜ', 'onɡ2')  # das Modell schreibt -ong meist als ein Zeichen mit Ton
OHNE_ONG = ('ʊ', 'o', 'u', 'o5', 'u5', 'oɜ', 'uɜ', 'o2', 'u2')


def fehlt(r):
    """-ong zählt nur als fehlend, wenn das Modell am Ende auch ohne Vorgabe kein onɡ/ŋ hört (Frau G spricht es oft als
    onɡ5 mit kleinem Abstand zu o, klingt aber nasal)."""
    if r['dx'] is None and re.search(r'(onɡ[52ɜ]?|ŋ)$', r['g']):
        return False
    return r['p'] < 0.5 and r['d'] < 1


def messe(f, p):
    x = A.load16(f)
    iv = A.proc(x, sampling_rate=16000, return_tensors='pt').input_values
    with torch.no_grad():
        lg = A.model(iv).logits[0]
    lp = torch.log_softmax(lg, -1); lpn = lp.numpy(); lpu = lp.unsqueeze(1)
    seq = [A.T[t] for s in A.tokens(p) for t in A.syl(s)[1]]
    k = len(seq) - 1
    if A.V[seq[k]] not in NASAL:
        return None
    L = lambda tail: A.loss(lpu, vor + [A.T[t] for t in tail])
    if A.V[seq[k - 1]] == 'ʊ':  # -ong
        vor = seq[:k - 1]
        mit = min([L([t]) for t in ONG] + [L([v, n]) for v in ('ʊ', 'o', 'u') for n in NASAL])
        ohne = min(L([t]) for t in OHNE_ONG)
        ziel = [A.T[t] for t in ONG + NASAL]
    else:
        vor = seq[:k]
        mit = min(L([n]) for n in NASAL); ohne = L([])
        ziel = [A.T[n] for n in NASAL]
    falsch = L(['ŋ' if A.V[seq[k]] == 'n' else 'n']) - L([A.V[seq[k]]]) if A.V[seq[k - 1]] != 'ʊ' else None
    st = A.align(lpn, seq).get(k - 1, [0, 0])[0]  # ab dem Vokal davor
    pmax = float(np.exp(lpn[st:, ziel]).sum(1).max()) if st < len(lpn) else 0.0
    g, prev = [], None
    for i in lg.argmax(-1).tolist():
        t = A.V[i]
        if t != prev and t != '<pad>':
            g.append(t)
        prev = t
    return {'d': round(ohne - mit, 1), 'p': round(min(pmax, 1.0), 2), 'dx': None if falsch is None else round(falsch, 1), 'g': ''.join(g)}


def aus_ergebnis(erg, auftrag):
    """Liste für messe() aus einer ergebnis.jsonl von produktion.py (Pfade relativ zu ihrem Ordner) und dem Auftrag."""
    auf = {(j['k'], j['stimme']): j for j in json.load(open(auftrag, encoding='utf8'))}
    d = os.path.dirname(os.path.abspath(erg)); liste = []
    for l in open(erg, encoding='utf8'):
        r = json.loads(l); j = auf.get((r['k'], r['stimme']))
        if 'f' in r and j:
            liste.append({'id': f"{r['stimme']}:{r['k']}", 'f': os.path.join(d, r['f']), 'p': j['n'] if j['typ'] == 'w' else j['p']})
    return liste


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('liste', nargs='?'); ap.add_argument('aus')
    ap.add_argument('--ergebnis', help='statt liste.json: ergebnis.jsonl von produktion.py (braucht --auftrag)')
    ap.add_argument('--auftrag')
    a = ap.parse_args()
    liste = aus_ergebnis(a.ergebnis, a.auftrag) if a.ergebnis else json.load(open(a.liste))
    fertig = set()
    if os.path.exists(a.aus):
        fertig = {json.loads(l)['id'] for l in open(a.aus)}
    n = 0
    with open(a.aus, 'a') as fo:
        for e in liste:
            if e['id'] in fertig:
                continue
            try:
                r = messe(e['f'], e['p'])
            except Exception as ex:
                print('FEHLER', e['id'], repr(ex), file=sys.stderr); continue
            if r is None:  # endet nicht auf -n/-ng
                continue
            r = {'id': e['id'], **r}; r['fehlt'] = fehlt(r); n += r['fehlt']
            fo.write(json.dumps(r, ensure_ascii=False) + '\n'); fo.flush()
    print(n, 'neu gemessene Aufnahmen ohne hörbaren Nasal am Ende (fehlt: true in', a.aus + ')')
