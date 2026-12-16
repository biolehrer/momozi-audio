"""Mann-B-Aufnahmen mit verschluckten Anlauten (x, q, s, sh …) neu sprechen und die deutlichste Fassung wählen.

    python nachbau_anlaut.py --liste <liste.json> --out <ordner> [--versuche 6] [--batch 3]

liste.json: [{"k", "typ": "w"|"s", "zh", "p"|"n", "ziel": [Silbenindex, …]}] – `ziel` sind die Silben (gezählt über die
Pinyin-Silben mit Tonziffer), deren Anlaut deutlich werden soll. Je Eintrag entstehen bis zu `--versuche` Fassungen in
<out>/mann-b/<typ>/<name>-<n>.wav; jede wird mit SenseVoice gegengehört (wie produktion.py) und mit dem Lautmodell
gemessen (anlaut_mass.py): Dauer des stimmlosen Rauschens je Zielanlaut und wie sehr das Modell den Anlaut braucht.
Ergebnis je Fassung in <out>/messung.jsonl; fortsetzbar.
"""
import argparse, hashlib, json, os, re, sys
import numpy as np, soundfile as sf, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ki_pruefen as P  # noqa: E402
from asr import SenseVoice  # noqa: E402
from anlaut_mass import messe  # noqa: E402
from pypinyin import lazy_pinyin, Style  # noqa: E402

REF = "大家好，今天我们学习几个新词。请听好：朋友，喜欢，吃饭。我们一起慢慢读。"
han = lambda s: re.sub(r"[^一-鿿]", "", s)
# Rauschdauer (ms), unter der ein Anlaut als verschluckt gilt (Frau G liegt bei x im Mittel bei 85 ms, unter 50 ms nur 3 %)
GRENZE = {"x": 50, "s": 50, "sh": 30, "q": 40, "ch": 35, "c": 40}

ap = argparse.ArgumentParser()
ap.add_argument("--liste", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--versuche", type=int, default=6); ap.add_argument("--batch", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
MES = os.path.join(a.out, "messung.jsonl")
fertig = {}
if os.path.exists(MES):
    for l in open(MES, encoding="utf8"):
        r = json.loads(l); fertig[r["k"]] = fertig.get(r["k"], 0) + 1
jobs = [j for j in json.load(open(a.liste, encoding="utf8")) if fertig.get(j["k"], 0) < a.versuche]
print(len(jobs), "Einträge offen", flush=True)

from qwen_tts import Qwen3TTSModel  # noqa: E402
model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32, attn_implementation="sdpa")
prompt = model.create_voice_clone_prompt(ref_audio=os.path.join(HERE, "vorlagen", "mann-b.wav"), ref_text=REF)
sv = SenseVoice()


def erkennung(j, w, sr):
    x16 = P.resample_16k(w, sr)
    s = han(j["zh"])
    n = j["n"] if j["typ"] == "w" else " ".join(lazy_pinyin(s, style=Style.TONE3, neutral_tone_with_five=True))
    r = sv.evaluate([{"s": s, "n": n}], [x16.astype(np.float32)])[0]
    return {"asr": r["asr"], "cls": r["cls"], "ton": r["ton"], "ok": r["cls"] in ("gleich", "gleiche_lesung") and bool(r["ton"])}


with open(MES, "a", encoding="utf8") as out:
    for j in jobs:
        name = hashlib.sha1(j["k"].encode("utf8")).hexdigest()[:12]
        n0 = fertig.get(j["k"], 0)
        text = j["zh"] + "。" if j["typ"] == "w" else j["zh"]
        cap = max(60, int(12 * (0.8 * len(han(j["zh"])) + 2))) if j["typ"] == "w" else int(12 * (0.5 * len(han(j["zh"])) + 3))
        while n0 < a.versuche:
            b = min(a.batch, a.versuche - n0)
            wavs, sr = model.generate_voice_clone(text=[text] * b, language="Chinese", voice_clone_prompt=prompt, max_new_tokens=cap)
            for w in wavs:
                w = np.asarray(w, dtype=np.float32); n0 += 1
                rel = f"mann-b/{j['typ']}/{name}-{n0}.wav"; pfad = os.path.join(a.out, rel)
                os.makedirs(os.path.dirname(pfad), exist_ok=True); sf.write(pfad, w, sr, subtype="PCM_16")
                zu_lang = len(w) / sr >= cap / 12 * 0.95
                silben, _, _ = messe(pfad, j.get("p") or j["n"])
                ziel = [s for s in silben if s["i"] in j["ziel"]]
                schwach = [s for s in silben if s["a"] in GRENZE and s["fd"] < GRENZE[s["a"]] and s["i"] not in j["ziel"]]
                out.write(json.dumps({"k": j["k"], "typ": j["typ"], "f": rel, "versuch": n0, "dauer": round(len(w) / sr, 2), "zu_lang": zu_lang,
                                      **erkennung(j, w, sr), "ziel": ziel, "sonst_schwach": schwach}, ensure_ascii=False) + "\n")
            out.flush()
        print(j["k"], flush=True)
