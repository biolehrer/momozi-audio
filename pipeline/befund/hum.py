"""Brummen vor dem Anlaut erkennen: stimmhafter, tieffrequenter Abschnitt (Energie fast nur unter 700 Hz) vor der Lösung
bzw. dem Reibegeräusch des ersten Konsonanten (Prüfbericht 06.12.2026, Abschnitt 6.1)."""
import numpy as np

SR = 24000
WIN, HOP = 256, 48  # 10,7 ms Fenster, 2 ms Schritt


def bands(y):
    n = max(1, 1 + (len(y) - WIN) // HOP)
    w = np.hanning(WIN)
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, (0, WIN)), WIN)[::HOP][:n] * w
    S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(WIN, 1 / SR)
    lf = S[:, f < 700].sum(1); hf = S[:, f >= 2000].sum(1); tot = S.sum(1) + 1e-12
    return lf, hf, tot


def analyze(y, max_ms=400):
    """-> dict(onset, cons, hum_ms, hum_db, lf_ratio) in Samples; cons = Beginn von Lösung/Reibegeräusch.
    Fenstermitte: Schritt k deckt y[k*HOP : k*HOP+WIN] ab."""
    y = np.asarray(y, dtype=np.float64)
    lf, hf, tot = bands(y)
    peak = tot.max()
    db = 10 * np.log10(tot / peak)
    k0 = int(np.argmax(db > -50))  # erstes Fenster mit Signal
    lim = min(len(tot), k0 + int(max_ms / 2))
    hseg = hf[k0:lim]
    if len(hseg) < 5:
        return None
    href = hseg.max()
    # Konsonant beginnt: Hochfrequenzenergie erreicht −18 dB ihres Höchstwerts im Anlaufbereich
    kc = k0 + int(np.argmax(hseg > href * 10 ** (-18 / 10)))
    pre = slice(k0, kc)
    if kc - k0 < 3:
        return dict(onset=k0 * HOP, cons=kc * HOP, hum_ms=0.0, hum_db=-99.0, lf_ratio=0.0)
    ratio = float(lf[pre].sum() / tot[pre].sum())
    # nur der Teil, der wirklich tief und hörbar ist (über −45 dB zur Spitze)
    voiced = (lf[pre] / tot[pre] > 0.7) & (db[pre] > -45)
    hum_ms = float(voiced.sum() * HOP / SR * 1000)
    hum_db = float(db[pre][voiced].max()) if voiced.any() else -99.0
    return dict(onset=k0 * HOP, cons=kc * HOP, hum_ms=hum_ms, hum_db=hum_db, lf_ratio=ratio)


def is_hum(r, min_ms=10, min_db=-40):
    return r is not None and r['hum_ms'] >= min_ms and r['hum_db'] > min_db and r['lf_ratio'] > 0.6


# ---------------------------------------------------------------------------------------------------------------------
# Schnitt im Roh-Audio (vor tidy/MP3)
from scipy.signal import butter, sosfilt, sosfiltfilt

STOP_PH = set('ㄅㄆㄉㄊㄍㄎ')  # b p d t g k
FRIC_PH = set('ㄈㄙㄒㄘㄑㄗㄓㄐ')  # f s x c q z zh j (sh ch h sind laut Bericht nicht betroffen)
UNASP = set('ㄅㄉㄍ')
_HP2 = butter(4, 2000, 'highpass', fs=SR, output='sos')
_HP9 = butter(4, 900, 'highpass', fs=SR, output='sos')


def env(x, win=24):
    """gleitender Effektivwert (1 ms)"""
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    e = np.sqrt(np.maximum(0, (c[win:] - c[:-win]) / win))
    return np.concatenate([e, np.full(win - 1, e[-1] if len(e) else 0.0)])


def consonant_onset(region, ph):
    """Beginn von Lösung bzw. Reibegeräusch (Samples in region): erste Stelle, an der die Energie über 2 kHz einen
    großen Teil der Gesamtenergie trägt (höchstens 8 dB darunter) und hörbar ist (höchstens 30 dB unter ihrem Maximum).
    Davor liegendes Brummen hat fast nur Energie unter 700 Hz."""
    x = region.astype(np.float64)
    h = env(sosfilt(_HP2, x), 48); al = env(x, 48)
    if h.max() <= 0:
        return None
    share = 20 * np.log10(h / np.maximum(al, 1e-12) + 1e-12)
    ok = share >= -8
    if ph not in UNASP:  # behauchte Laute: Behauchung kann noch Stimme tragen, dann zählt der Anstieg des Anteils
        ok |= (share >= np.minimum.accumulate(share) + 10) & (share >= -20)
    ok &= h >= h.max() * 10 ** (-30 / 20)
    if not ok.any():
        return None
    i = int(np.argmax(ok))
    return max(0, i - 24)  # Hüllkurve über 2 ms: Anfang etwas früher


def dehum(audio, a, vstart, ph, peak_ref):
    """audio: Roh-Audio der ganzen Erzeugung, a: bisheriger Schnitt, vstart: Vokalanfang laut Modell (Samples),
    ph: erster Laut (Kokoro-Zeichen), peak_ref: Gesamtenergie-Spitze (Fenster) des Wortes.
    -> (neuer Schnitt, Hochpass-Bereich oder None, Info)"""
    if ph not in STOP_PH and ph not in FRIC_PH:
        return a, None, {'grund': 'anlaut'}
    hi = min(len(audio), vstart + int(0.04 * SR))
    region = audio[a:hi]
    on = consonant_onset(region, ph)
    if on is None:
        return a, None, {'grund': 'kein_anlaut'}
    info = {'on_ms': round(on / SR * 1000, 1), 'hum_ms': 0.0, 'hum_db': None}
    new_a = a
    if on >= 48:
        pre = region[:on]
        lf, hf, tot = bands(pre) if len(pre) >= WIN else bands(np.pad(pre, (0, WIN - len(pre))))
        db = 10 * np.log10(tot / peak_ref)
        voiced = (lf / tot > 0.7) & (db > -50)
        info['hum_ms'] = float(voiced.sum() * HOP / SR * 1000)
        info['hum_db'] = round(float(db[voiced].max()), 1) if voiced.any() else None
        if info['hum_ms'] >= 6:
            new_a = a + max(0, on - SR // 500)
    hp = None
    if ph not in UNASP:
        # stimmhafter Rest im Reibegeräusch/der Behauchung direkt nach dem Einsatz (höchstens 30 ms): Hochpass 900 Hz
        seg = audio[a + on: a + on + int(0.03 * SR)]
        if len(seg) >= WIN:
            lf2, _, tot2 = bands(seg)
            r = lf2 / tot2
            n_mix = int(np.argmax(r < 0.5)) if (r < 0.5).any() else len(r)
            if n_mix >= 2 and float(np.max(10 * np.log10(tot2[:n_mix] / peak_ref))) > -45:
                hp = (a + on, a + on + min(len(seg), n_mix * HOP + WIN // 2))
                info['hp_ms'] = round((hp[1] - hp[0]) / SR * 1000, 1)
    info['schnitt_ms'] = round((new_a - a) / SR * 1000, 1)
    return new_a, hp, info


def apply_hp(audio, hp, fade=96):
    """Hochpass im Bereich hp=(von, bis) des Roh-Audios, 4 ms Überblendung an beiden Rändern"""
    if not hp:
        return audio
    x = audio.copy(); s, e = hp
    s0, e0 = max(0, s - fade), min(len(x), e + fade)
    f = sosfiltfilt(_HP9, x[s0:e0].astype(np.float64)).astype(x.dtype)
    w = np.ones(e0 - s0)
    w[: s - s0] = np.linspace(0, 1, s - s0); w[len(w) - (e0 - e):] = np.linspace(1, 0, e0 - e)
    x[s0:e0] = (1 - w) * x[s0:e0] + w * f
    return x


def screen(y, ph):
    """Prüfung einer fertigen (dekodierten) Datei: Brummen vor dem Anlaut und stimmhafter Rest direkt danach (ms)"""
    y = np.asarray(y, dtype=np.float64)
    lf, hf, tot = bands(y); peak = tot.max()
    k0 = int(np.argmax(10 * np.log10(tot / peak) > -50))
    s0 = max(0, k0 * HOP - 240)
    region = y[s0: s0 + int(0.3 * SR)]
    on = consonant_onset(region, ph)
    if on is None:
        return None
    pre = region[:on]
    hum_ms = hum_db = 0.0
    if len(pre) >= WIN:
        lf1, _, t1 = bands(pre); db1 = 10 * np.log10(t1 / peak); v = (lf1 / t1 > 0.7) & (db1 > -50)
        hum_ms = float(v.sum() * HOP / SR * 1000); hum_db = float(db1[v].max()) if v.any() else -99.0
    mix_ms = 0.0
    if ph not in UNASP:
        seg = region[on: on + int(0.03 * SR)]
        if len(seg) >= WIN:
            lf2, _, t2 = bands(seg); r = lf2 / t2; db2 = 10 * np.log10(t2 / peak)
            n_mix = int(np.argmax(r < 0.5)) if (r < 0.5).any() else len(r)
            if n_mix and db2[:n_mix].max() > -45:
                mix_ms = float(n_mix * HOP / SR * 1000)
    return dict(on_ms=round((s0 + on) / SR * 1000, 1), hum_ms=hum_ms, hum_db=round(hum_db, 1), mix_ms=mix_ms)
