"""Qwen3-Aufnahmen (Frau G, Mann B) für die App aufbereiten und index.json / index-m.json neu schreiben.

    python einbau.py --prod <qwen3-produktion> --repo <momozi-audio> [--version 2026-12-15.1] [--jobs 4] [--limit N]

Quelle: die Teilläufe in <prod>/*/ergebnis.jsonl (produktion.py), Nachbesserungen in <prod>/nachsitzer/ergebnis.jsonl
(ersetzen die Zeile gleichen Schlüssels; „bleibt_alt“ behält die bisherige Aufnahme).
Je Aufnahme: Stille vorn und hinten weg (Schwelle 45 dB unter der Spitze, 30 ms Rand vorn, 60 ms hinten), dann wie
bisher ki_aussprache.tidy (Lautstärke, Blenden, 100 ms Stille) und to_mp3. Die MP3 wird dekodiert und mit SenseVoice
gegengehört; dieselbe Erkennung liefert die Wortzeiten `t` der Sätze (Abspielzeit der dekodierten Datei, also mit den
46 ms Decoder-Vorlauf wie bisher).
Wörter und Sätze ohne neue Aufnahme behalten ihre Datei und bekommen `v` mit ihrer bisherigen Stimme.
"""
import argparse, datetime, difflib, glob, io, json, os, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hashlib  # noqa: E402
import lameenc  # noqa: E402

# wie ki_aussprache.tidy / to_mp3 und build_index.hashed (dort hängen sie an Kokoro, das hier nicht gebraucht wird)
SAMPLE_RATE, TARGET_RMS, PEAK_LIMIT, KEEP_DAYS = 24000, 0.11, 0.95, 30
KOKORO = {'model': 'Kokoro v1.1-zh', 'license': 'Apache 2.0', 'url': 'https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh'}


def tidy(audio):
    rms = float(np.sqrt(np.mean(audio ** 2))) or 1.0
    peak = float(np.max(np.abs(audio))) or 1.0
    audio = audio * min(TARGET_RMS / rms, PEAK_LIMIT / peak)
    fade = min(len(audio), int(SAMPLE_RATE * 0.04)); audio[-fade:] *= np.linspace(1, 0, fade)
    fade_in = min(len(audio), int(SAMPLE_RATE * 0.004)); audio[:fade_in] *= np.linspace(0, 1, fade_in)
    pad = np.zeros(int(SAMPLE_RATE * 0.1), dtype=np.float32)
    return np.concatenate([pad, audio.astype(np.float32), pad])


def to_mp3(audio):
    enc = lameenc.Encoder(); enc.set_bit_rate(64); enc.set_in_sample_rate(SAMPLE_RATE); enc.set_channels(1); enc.set_quality(2)
    return enc.encode((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()) + enc.flush()


def hashed(src, stem):
    stem = re.sub(r'\.[0-9a-f]{8}$', '', stem)
    return f'{stem}.{hashlib.sha1(src.read_bytes()).hexdigest()[:8]}.mp3'

QWEN = {'model': 'Qwen3-TTS 1.7B Base (Stimmklon)', 'license': 'Apache 2.0', 'url': 'https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base'}
NAMEN = {'frau-g': 'frau-g', 'mann-b': 'mann-b'}
han = lambda s: re.sub(r'[^一-鿿]', '', s)


WEG = set()


def quellen(prod):
    """(k, stimme) -> (wav, Zeile) aus allen Teilläufen, Nachbesserungen zuletzt."""
    q = {}
    for erg in sorted(glob.glob(f'{prod}/*/ergebnis.jsonl')):
        d = os.path.dirname(erg)
        if os.path.basename(d) == 'nachsitzer':
            continue
        for l in open(erg, encoding='utf8'):
            r = json.loads(l)
            if 'f' in r:
                q[(r['k'], r['stimme'])] = (f"{d}/{r['f']}", r)
    alt = set()
    ns = f'{prod}/nachsitzer/ergebnis.jsonl'
    if os.path.exists(ns):
        for l in open(ns, encoding='utf8'):
            r = json.loads(l)
            if r['entscheid'] == 'bleibt_alt':
                q.pop((r['k'], r['stimme']), None); alt.add((r['k'], r['stimme']))
            elif r['entscheid'] == 'weglassen':  # keine brauchbare Fassung: Eintrag fällt weg, die App spielt die andere Stimme
                q.pop((r['k'], r['stimme']), None); WEG.add((r['k'], r['stimme']))
            else:
                q[(r['k'], r['stimme'])] = (f"{prod}/nachsitzer/{r['f']}", r)
    return q, alt


_rec = None


def erkenner():
    global _rec
    if _rec is None:
        import sherpa_onnx
        d = HERE.parent / 'models' / 'sv'
        _rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=f'{d}/model.int8.onnx', tokens=f'{d}/tokens.txt', language='zh', use_itn=False, num_threads=1)
    return _rec


def atem_am_ende(db, top, laut, s0, e, schwerpunkt):
    """Letzter Abschnitt s0..e nach >= 150 ms Pause: kurz, leise (Spitze 20 dB unter dem Lautesten) und stimmlos."""
    vorher = np.where(laut[:s0])[0]
    return bool(len(vorher) and s0 - vorher[-1] > 15 and e - s0 < 30 and db[s0:e + 1].max() < top - 20 and
                np.median([schwerpunkt(i) for i in range(s0, e + 1)]) > 2200)


def zuschnitt(x, sr):
    """Stille, Summen und Atem an den Rändern abschneiden.

    Qwen-Aufnahmen beginnen oft mit leisem Summen (Mann B, bis 1 s) und enden mit
    Summen oder einem Atemzug. Kern ist, was höchstens 32 dB (Anfang) bzw. 35 dB
    (Ende) unter dem lautesten Stück liegt. Davor bleiben nur Reibe- und Hauchlaute
    (Schwerpunkt ≥ 1,8 kHz, z. B. s, x, f, h) und 40 ms Einschwingen, dahinter
    höchstens 120 ms Ausklang; ein einzelner stimmloser Rest nach einer Pause
    (Atemzug) zählt nicht zum Kern.
    """
    fr = int(sr * 0.01); n = len(x) // fr
    if n < 3:
        return x
    frames = x[:n * fr].reshape(n, fr)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9); top = db.max()
    win = np.hanning(2 * fr); fq = np.fft.rfftfreq(2 * fr, 1 / sr)

    def schwerpunkt(i):
        seg = x[i * fr:i * fr + 2 * fr]
        if len(seg) < 2 * fr:
            seg = np.pad(seg, (0, 2 * fr - len(seg)))
        s = np.abs(np.fft.rfft(seg * win))
        return float((s * fq).sum() / (s.sum() + 1e-12))

    a = int(np.where(db > top - 32)[0][0]); k = a
    while a > 0 and db[a - 1] > top - 50 and (k - a < 4 or schwerpunkt(a - 1) >= 1800):
        a -= 1
    laut = db > top - 35
    e = int(np.where(laut)[0][-1])
    # letzter Abschnitt nach >= 150 ms Pause, stimmlos und kurz: Atemzug
    s0 = e
    while s0 > 0 and laut[s0 - 1]:
        s0 -= 1
    vorher = np.where(laut[:s0])[0]
    if atem_am_ende(db, top, laut, s0, e, schwerpunkt):
        e = int(vorher[-1])
    b = e
    while b + 1 < n and db[b + 1] > top - 50 and b - e < 12:
        b += 1
    return x[max(0, a * fr - int(sr * 0.02)):min(len(x), (b + 1) * fr + int(sr * 0.06))]


def py_ohne_ton(c):
    from pypinyin import lazy_pinyin
    return lazy_pinyin(c)[0]


def wortzeiten(p, zh, text, ts, ende):
    """Start/Ende (ms) je Wortgruppe von `p` (durch / getrennt) aus den Zeichenzeiten der Erkennung."""
    # Wortgruppen wie in der App: durch / getrennt, Satzzeichen trennen ebenfalls
    gruppen = [g for g in re.split(r'/|\s[^\sa-zü0-9]+(?=\s|$)', p) if re.search(r'[a-zü]+[1-5]', g.replace('v', 'ü'))]
    n = [len(re.findall(r'[a-zü]+[1-5]', g.replace('v', 'ü'))) for g in gruppen]
    ziel = han(zh)
    if sum(n) != len(ziel) or not ts:
        return None
    a, b = [py_ohne_ton(c) for c in text], [py_ohne_ton(c) for c in ziel]
    zeit = [None] * len(ziel)
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for i in range(blk.size):
            zeit[blk.b + i] = ts[blk.a + i]
    bek = [i for i, z in enumerate(zeit) if z is not None]
    if not bek:
        return None
    for i in range(len(zeit)):  # Lücken linear auffüllen
        if zeit[i] is None:
            l = max([j for j in bek if j < i], default=None); r = min([j for j in bek if j > i], default=None)
            if l is None: zeit[i] = zeit[r]
            elif r is None: zeit[i] = min(ende, zeit[l] + 0.2 * (i - l))
            else: zeit[i] = zeit[l] + (zeit[r] - zeit[l]) * (i - l) / (r - l)
    starts, pos = [], 0
    for k in n:
        starts.append(max(0.0, zeit[pos] - 0.04)); pos += k
    out = []
    for i, s in enumerate(starts):
        e = starts[i + 1] - 0.02 if i + 1 < len(starts) else ende
        out.append([int(round(s * 1000)), int(round(max(e, s + 0.05) * 1000))])
    return out


CACHE = os.environ.get('EINBAU_CACHE', '/tmp/einbau-cache')


def bearbeite(job):
    wav, j = job['wav'], job['j']
    key = hashlib.sha1(f"z2|{wav}|{os.path.getmtime(wav)}|{j['k']}|{j['stimme']}|{j.get('p', '')}".encode()).hexdigest()
    cp = f'{CACHE}/{key}'
    if os.path.exists(cp + '.json'):
        r = json.load(open(cp + '.json', encoding='utf8')); r['mp3'] = open(cp + '.mp3', 'rb').read()
    else:
        r = _bearbeite(wav, j)
        os.makedirs(CACHE, exist_ok=True)
        open(cp + '.mp3', 'wb').write(r['mp3'])
        json.dump({k: v for k, v in r.items() if k != 'mp3'}, open(cp + '.json', 'w', encoding='utf8'), ensure_ascii=False)
    if 'q' in j:
        r['q'] = j['q']
    return r


def _bearbeite(wav, j):
    x, sr = sf.read(wav, dtype='float32')
    assert sr == SAMPLE_RATE, (wav, sr)
    y = tidy(zuschnitt(x, sr))
    mp3 = to_mp3(y)
    dek, _ = sf.read(io.BytesIO(mp3), dtype='float32')
    from ki_pruefen import resample_16k, classify, heard_tones
    rec = erkenner(); s = rec.create_stream(); s.accept_waveform(16000, resample_16k(dek, sr)); rec.decode_stream(s)
    text, ts = s.result.text.strip(), list(s.result.timestamps)
    r = {'k': j['k'], 'stimme': j['stimme'], 'typ': j['typ'], 'mp3': mp3, 'd': int(round(len(y) / sr * 1000)), 'asr': text}
    if j['typ'] == 's':
        from pypinyin import lazy_pinyin, Style
        z = han(j['zh']); n = ' '.join(lazy_pinyin(z, style=Style.TONE3, neutral_tone_with_five=True))
        r['cls'] = classify(z, n, text); r['p'] = j['p']  # Pinyin des gesprochenen Textes, nicht des alten Index
        # Ende: hörbares Ende in Abspielzeit (100 ms Stille hinten, 46 ms Decoder-Vorlauf vorn)
        r['t'] = wortzeiten(j['p'], j['zh'], han(text), ts, len(y) / sr - 0.1 + 0.046)
    else:
        z = han(j['zh']); r['cls'] = classify(z, j['n'], text)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prod', required=True); ap.add_argument('--repo', required=True)
    ap.add_argument('--version', default=datetime.date.today().isoformat() + '.1')
    ap.add_argument('--jobs', type=int, default=os.cpu_count()); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--protokoll', default='einbau-protokoll.jsonl')
    ap.add_argument('--silben', help='silben-auswahl.jsonl: eigene Silbenaufnahmen {k, stimme, f, zeichen, q}')
    ap.add_argument('--probe', help='Ordner mit frau-g.wav und mann-b.wav für die Stimmprobe')
    a = ap.parse_args(); repo = Path(a.repo)
    auftrag = json.load(open(HERE / 'auftrag.json', encoding='utf8'))
    q, alt = quellen(a.prod)
    jobs = [{'wav': q[(j['k'], j['stimme'])][0], 'j': j} for j in auftrag if (j['k'], j['stimme']) in q]
    # Wörter, die nachträglich dazukamen (Mehrfachlesungen aus bleibt_alt.json): Auftrag aus dem Schlüssel
    im_auftrag = {(j['k'], j['stimme']) for j in auftrag}
    jobs += [{'wav': q[(k, st)][0], 'j': {'k': k, 'stimme': st, 'typ': 'w', 'zh': k.split('|')[0], 'n': k.split('|')[1]}}
             for (k, st) in sorted(q) if (k, st) not in im_auftrag and '|' in k]
    # Silbentabelle: eigene Aufnahmen über ein Zeichen mit genau dieser Lesung (Schlüssel '§silbe')
    if a.silben:
        for l in open(a.silben, encoding='utf8'):
            r = json.loads(l)
            jobs.append({'wav': r['f'], 'j': {'k': '§' + r['k'], 'stimme': r['stimme'], 'typ': 'w', 'zh': r['zeichen'], 'n': r['k'], 'q': r['q']}})
    if a.limit: jobs = jobs[:a.limit]
    print(len(jobs), 'Aufnahmen,', len(alt), 'bleiben alt', flush=True)
    neu = {}
    with Pool(a.jobs) as pool, open(a.protokoll, 'w', encoding='utf8') as prot:
        for i, r in enumerate(pool.imap_unordered(bearbeite, jobs, chunksize=8)):
            neu[(r['k'], r['stimme'])] = r
            prot.write(json.dumps({k: v for k, v in r.items() if k != 'mp3'}, ensure_ascii=False) + '\n')
            if (i + 1) % 1000 == 0: print(i + 1, flush=True)

    today = datetime.date.today().isoformat(); sp_ = repo / 'veraltet.json'
    stale = json.loads(sp_.read_text(encoding='utf8')) if sp_.exists() else {}

    def ablegen(r, ordner, stem, alt_f):
        p = repo / ordner / f'{stem}.tmp'
        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(r['mp3'])
        f = f'{ordner}/{hashed(p, stem)}'; p.rename(repo / f)
        if alt_f and alt_f != f: stale.setdefault(alt_f, today)
        return f

    stamm = lambda f: re.sub(r'\.[0-9a-f]{8}$', '', Path(f).stem)
    idx = json.loads((repo / 'index.json').read_text(encoding='utf8'))
    idm = json.loads((repo / 'index-m.json').read_text(encoding='utf8'))
    voices = {}

    def stimme_von(e, standard):
        v = e.get('v', standard); voices[v] = {'name': v, **(QWEN if v in NAMEN else KOKORO)}; return v

    # Frau: Wörter und Sätze (Männerrollen in Gesprächen sprechen Mann B)
    w = {}
    for k, e in idx['words'].items():
        r = neu.get((k, 'frau-g'))
        if r: w[k] = {'f': ablegen(r, str(Path(e['f']).parent), stamm(e['f']), e['f']), 'd': r['d']}
        else: w[k] = {**e, 'v': stimme_von(e, idx['voice']['name'])}
    s = {}
    for sid, e in idx['sentences'].items():
        st = 'mann-b' if e.get('v', '').startswith('zm') else 'frau-g'
        r = neu.get((sid, st))
        if r and r.get('t'):
            s[sid] = {'f': ablegen(r, str(Path(e['f']).parent), stamm(e['f']), e['f']), 'p': r.get('p', e['p']), 'd': r['d'], 't': r['t'],
                      **({'v': stimme_von({'v': st}, '')} if st != 'frau-g' else {})}
        else: s[sid] = {**e, 'v': stimme_von(e, idx['voice']['name'])}
    # Mann: Wörter (auch die bisher fehlenden), Lernsätze
    wm = {}
    for k in sorted(set(idm['words']) | {k for (k, st) in neu if st == 'mann-b' and '|' in k}):
        e = idm['words'].get(k); r = neu.get((k, 'mann-b'))
        if r:
            ref = e['f'] if e else str(Path(idx['words'][k]['f']).parent.parent / 'm' / Path(idx['words'][k]['f']).name)
            wm[k] = {'f': ablegen(r, str(Path(ref).parent), stamm(ref), e and e['f']), 'd': r['d']}
        elif e and (k, 'mann-b') not in WEG: wm[k] = {**e, 'v': stimme_von(e, idm['voice']['name'])}
    sm = {}
    for sid, e in idm.get('sentences', {}).items():
        r = neu.get((sid, 'mann-b'))
        if r and r.get('t'):
            sm[sid] = {'f': ablegen(r, str(Path(e['f']).parent), stamm(e['f']), e['f']), 'p': r.get('p', e['p']), 'd': r['d'], 't': r['t']}
        else: sm[sid] = {**e, 'v': stimme_von(e, idm['voice']['name'])}

    # Silbentabelle: gibt es einen neuen Einsilber mit genau dieser Silbe, verweist die Silbe darauf (niedrigste Stufe
    # zuerst, wie build_silben.existing); sonst eigene neue Aufnahme (--silben); sonst bleibt die alte Datei mit ihrer Stimme
    def einsilber(words):
        out = {}
        for k, e in sorted(words.items(), key=lambda kv: kv[1]['f']):
            z, n = k.split('|')
            if len(z) == 1 and 'v' not in e and n[-1] in '1234' and ' ' not in n:
                out.setdefault(n.lower(), k)
        return out

    def silben(syl, words, standard, st, ordner):
        have, out = einsilber(words), {}
        for k, e in syl.items():
            r = neu.get(('§' + k, st))
            if k in have:
                src = have[k]; out[k] = {'f': words[src]['f'], 'd': words[src]['d'], 'w': src}
                if 'w' not in e and e['f'] != out[k]['f']: stale.setdefault(e['f'], today)
            elif r:
                alt_f = None if 'w' in e else e['f']
                out[k] = {'f': ablegen(r, ordner, k, alt_f), 'd': r['d'], 'q': r['q']}
            elif e.get('w') in words:
                out[k] = {x: y for x, y in e.items() if x != 'v'} | {'f': words[e['w']]['f'], 'd': words[e['w']]['d']} | ({'v': words[e['w']]['v']} if 'v' in words[e['w']] else {})
            else:
                out[k] = {**e, 'v': stimme_von(e, standard)}
        return out

    syl = silben(idx.get('syllables', {}), w, idx['voice']['name'], 'frau-g', 'pinyin')
    sylm = silben(idm.get('syllables', {}), wm, idm['voice']['name'], 'mann-b', 'pinyin-m')
    for e in list(w.values()) + list(s.values()) + list(syl.values()) + list(wm.values()) + list(sm.values()) + list(sylm.values()):
        if 'v' in e: voices[e['v']] = {'name': e['v'], **(QWEN if e['v'] in NAMEN else KOKORO)}

    def vs(d):
        used = {e['v'] for sec in d for e in sec.values() if 'v' in e}
        return {v: voices[v] for v in sorted(used)}
    m_scope = 'words sentences syllables'
    neu_idx = {'version': a.version, 'voice': {'name': 'frau-g', **QWEN}, 'voices': vs([w, s, syl]), 'words': dict(sorted(w.items())),
               'sentences': dict(sorted(s.items())), 'syllables': dict(sorted(syl.items())),
               'variants': {'m': {'index': 'index-m.json', 'voice': 'mann-b', 'version': a.version, 'scope': m_scope}}, 'sample': idx['sample']}
    neu_idm = {'version': a.version, 'voice': {'name': 'mann-b', **QWEN}, 'voices': vs([wm, sm, sylm]), 'words': dict(sorted(wm.items())),
               'sample': idm['sample'], 'sentences': dict(sorted(sm.items())), 'syllables': dict(sorted(sylm.items()))}
    # Stimmprobe: neue Aufnahme aus --probe (frau-g.wav, mann-b.wav), sonst bleibt die alte Stimme
    for d_, alt_, st in ((neu_idx, idx, 'frau-g'), (neu_idm, idm, 'mann-b')):
        wav = Path(a.probe) / f'{st}.wav' if a.probe else None
        if wav and wav.exists():
            x, sr = sf.read(wav, dtype='float32'); y = tidy(zuschnitt(x, sr))
            alt_f = alt_['sample']['f']
            f = ablegen({'mp3': to_mp3(y)}, str(Path(alt_f).parent), stamm(alt_f), alt_f)
            d_['sample'] = {'zh': alt_['sample']['zh'], 'p': alt_['sample']['p'], 'f': f, 'd': int(round(len(y) / sr * 1000))}
        elif 'v' not in d_['sample']:
            d_['sample'] = {**d_['sample'], 'v': alt_['voice']['name']}
            d_['voices'][alt_['voice']['name']] = {'name': alt_['voice']['name'], **KOKORO}
    live = {e['f'] for d_ in (neu_idx, neu_idm) for sec in ('words', 'sentences', 'syllables') for e in d_[sec].values()}
    live |= {neu_idx['sample']['f'], neu_idm['sample']['f']}
    limit = (datetime.date.today() - datetime.timedelta(days=KEEP_DAYS)).isoformat()
    for f, since in list(stale.items()):
        if f in live: del stale[f]
        elif since < limit:
            if (repo / f).exists(): (repo / f).unlink()
            del stale[f]
    sp_.write_text(json.dumps(stale, ensure_ascii=False, indent=0, sort_keys=True), encoding='utf8')
    (repo / 'index.json').write_text(json.dumps(neu_idx, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    (repo / 'index-m.json').write_text(json.dumps(neu_idm, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
    from collections import Counter
    print('neu:', Counter(st for (_, st) in neu), 'Erkennung:', Counter((r['typ'], r['cls']) for r in neu.values()).most_common(8))
    print('ohne Wortzeiten:', [k for k, r in neu.items() if r['typ'] == 's' and not r.get('t')][:20])


if __name__ == '__main__':
    main()
