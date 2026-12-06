"""Stille am Dateiende verlustfrei kürzen: ganze MP3-Rahmen am Ende weglassen (nichts wird neu kodiert).
Ein Rahmen (MPEG-2 Layer III, 24 kHz) ergibt 576 Samples; die Rahmen davor dekodieren unverändert."""
import math
import numpy as np
import post
from lib import decode, SR

BITRATES = {  # (Version, Index) -> kbit/s, Layer III
    1: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    2: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
}
RATES = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}


def frames(b):
    """-> [(Start, Länge)] aller Rahmen; wirft ValueError bei fremden Daten"""
    out, i = [], 0
    while i + 4 <= len(b):
        h = int.from_bytes(b[i:i + 4], 'big')
        if (h >> 21) & 0x7FF != 0x7FF:
            raise ValueError(f'kein Rahmenkopf bei {i}')
        ver = (h >> 19) & 3; layer = (h >> 17) & 3; bri = (h >> 12) & 15; sri = (h >> 10) & 3; pad = (h >> 9) & 1
        if layer != 1 or ver == 1 or sri == 3 or bri in (0, 15):
            raise ValueError(f'unerwarteter Rahmenkopf bei {i}')
        br = BITRATES[1 if ver == 3 else 2][bri] * 1000; sr = RATES[ver][sri]
        n = (144 if ver == 3 else 72) * br // sr + pad
        out.append((i, n)); i += n
    if i != len(b):
        raise ValueError('Rest am Ende')
    return out


def trim(b, keep_s=0.1):
    """-> (neue Bytes, alte Länge in Samples, neue Länge) – kürzt nur, wenn mindestens ein Rahmen wegfallen kann"""
    fr = frames(b)
    y = decode(b)
    end = post.audible_end(y)
    need = end + int(keep_s * SR)
    k = min(len(fr), max(1, math.ceil(need / 576)))
    if k >= len(fr):
        return b, len(y), len(y)
    nb = b[: fr[k - 1][0] + fr[k - 1][1]]
    y2 = decode(nb)
    n = min(len(y2), len(y))
    if not np.allclose(y2[: n], y[: n], atol=1e-6):
        diff = float(np.max(np.abs(y2[:n] - y[:n])))
        # zulässig ist nur eine Abweichung im letzten Rahmen (Überlappung), dort ist Stille
        bad = np.where(np.abs(y2[:n] - y[:n]) > 1e-6)[0]
        if len(bad) and bad[0] < n - 1152:
            raise ValueError(f'Dekodierung weicht ab (max {diff:.2e} ab Sample {bad[0]})')
    return nb, len(y), len(y2)
