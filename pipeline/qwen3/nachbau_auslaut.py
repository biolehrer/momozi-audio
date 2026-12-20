"""Wörter neu sprechen, deren Nasal am Ende (-n, -ng) fehlt, und Fassungen mit hörbarem Nasal sammeln.

    python nachbau_auslaut.py --liste <liste.json> --out <ordner> [--runden 6] [--batch 6]

liste.json: [{"k": "医院|yi1 yuan4", "stimme": "frau-g"|"mann-b"}] (Einträge mit "fehlt" aus auslaut_mass.py).

Qwen (vor allem Mann B) lässt den Nasal am Ende einer Äußerung oft fallen, auch vor Komma und bei neuen Versuchen
(Probelauf 20.12.2026: 0 von 24 Fassungen von 医院, 看, 面, 店 hatten ihn). Vor einem Konsonanten bleibt er erhalten.
Darum spricht die Stimme das Wort mit einer Folgesilbe, deren Anlaut an derselben Stelle gebildet wird – nach -n
„他“ (t), nach -ng „个“ (g) – und der Schnitt fällt in den stillen Verschluss davor (erster 5-ms-Rahmen unter
−35 dB nach dem Nasal, 12 ms ausgeblendet). Vom Folgewort ist so nichts zu hören. Frau G versucht es zuerst zweimal
wie in produktion.py („<Zeichen>。“), Mann B gleich mit Folgesilbe.

Je Runde entsteht für jeden offenen Eintrag eine Fassung (<out>/<stimme>/w/<name>-<n>.wav, schon geschnitten).
Geprüft wird wie in produktion.py (SenseVoice mit Ton, Einsilber zusätzlich Tonform) und mit auslaut_mass.messe:
Nasal deutlich bei p ≥ 0,8 und d ≥ 1,5 (-ong: das Modell hört am Ende onɡ/ŋ). Wer besteht, ist fertig.
Ergebnis je Fassung in <out>/messung.jsonl; fortsetzbar.
"""
import argparse, hashlib, json, os, re, sys
import numpy as np, soundfile as sf, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ki_pruefen as P  # noqa: E402
from asr import SenseVoice  # noqa: E402
import anlaut_mass as A  # noqa: E402
from auslaut_mass import messe  # noqa: E402

REF = "大家好，今天我们学习几个新词。请听好：朋友，喜欢，吃饭。我们一起慢慢读。"
STIMMEN = {"frau-g": (120, 500), "mann-b": (60, 300)}
FOLGE = {"n": ("他", "ta1"), "ng": ("个", "ge4")}
han = lambda s: re.sub(r"[^一-鿿]", "", s)


def deutlich(m):
    if m is None:
        return False
    if m["dx"] is None:  # -ong
        return bool(re.search(r"(onɡ[52ɜ]?|ŋ)$", m["g"])) and m["p"] >= 0.5
    return m["p"] >= 0.8 and m["d"] >= 1.5


def schnitt(w, sr, n_wort, folge):
    """Wort aus „Wort + Folgesilbe“: Schnitt im Verschluss des Folge-Anlauts. None, wenn kein Verschluss zu finden ist."""
    x = P.resample_16k(w, sr).astype(np.float32)
    iv = A.proc(x, sampling_rate=16000, return_tensors="pt").input_values
    with torch.no_grad():
        lp = torch.log_softmax(A.model(iv).logits[0], -1).numpy()
    wort = [A.T[t] for s in n_wort.split() for t in A.syl(s)[1]]
    sp = A.align(lp, wort + [A.T[t] for t in A.syl(folge)[1]])
    k = len(wort)
    if k not in sp or k - 1 not in sp:
        return None
    fr = int(sr * 0.005); a = int((sp[k - 1][0] * 0.02 + 0.04) * sr) // fr; b = int((sp[k][0] * 0.02 + 0.04) * sr) // fr
    grenze = np.abs(w).max() * 10 ** (-35 / 20)
    cut = next((i * fr for i in range(a, b + 1) if np.sqrt((w[i * fr:(i + 1) * fr] ** 2).mean()) < grenze), None)
    if cut is None:
        return None
    y = w[:cut].copy(); f = int(sr * 0.012); y[-f:] *= np.linspace(1, 0, f)
    return y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--liste", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--runden", type=int, default=6); ap.add_argument("--batch", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    MES = os.path.join(a.out, "messung.jsonl")
    zahl, gut = {}, set()
    if os.path.exists(MES):
        for l in open(MES, encoding="utf8"):
            r = json.loads(l); key = (r["k"], r["stimme"]); zahl[key] = zahl.get(key, 0) + 1
            if r["ok"]:
                gut.add(key)

    from qwen_tts import Qwen3TTSModel
    import parselmouth
    model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32, attn_implementation="sdpa")
    prompts, median = {}, {}
    for st, (lo, hi) in STIMMEN.items():
        vorlage = os.path.join(HERE, "vorlagen", f"{st}.wav")
        prompts[st] = model.create_voice_clone_prompt(ref_audio=vorlage, ref_text=REF)
        f = parselmouth.Sound(P.load_16k(vorlage).astype(np.float64), 16000).to_pitch_ac(time_step=0.005, pitch_floor=lo, pitch_ceiling=hi).selected_array["frequency"]
        median[st] = float(np.median(f[f > 0]))
    sv = SenseVoice()

    def tonform(x16, st, ton):
        """wie produktion.tonform: passt der Verlauf eines Einsilbers zum Ton? None, wenn nichts messbar ist."""
        lo, hi = STIMMEN[st]
        f = parselmouth.Sound(x16.astype(np.float64), 16000).to_pitch_ac(time_step=0.005, pitch_floor=lo, pitch_ceiling=hi).selected_array["frequency"]
        v = f[f > 0]
        if len(v) < 8:
            return None
        s = 12 * np.log2(v / median[st]); q = max(2, len(s) // 8)
        an, en, tief = s[:q].mean(), s[-q:].mean(), s.min()
        return bool({1: an > -1.5 and abs(en - an) < 3, 2: en - an > 1.5, 3: tief < -2.5, 4: an - en > 3}.get(ton, True))

    liste = json.load(open(a.liste, encoding="utf8"))
    for runde in range(a.runden):
        offen = [j for j in liste if (j["k"], j["stimme"]) not in gut and zahl.get((j["k"], j["stimme"]), 0) <= runde]
        print("Runde", runde + 1, len(offen), "offen", flush=True)
        for st in STIMMEN:
            gruppe = [j for j in offen if j["stimme"] == st]
            for i in range(0, len(gruppe), a.batch):
                teil = gruppe[i:i + a.batch]; texte = []
                for j in teil:
                    zh, n = j["k"].split("|"); n0 = zahl.get((j["k"], st), 0)
                    j["_folge"] = None if (st == "frau-g" and n0 < 2) else FOLGE["ng" if re.sub(r"\d", "", n.split()[-1]).endswith("ng") else "n"]
                    texte.append(zh + (j["_folge"][0] if j["_folge"] else "") + "。")
                cap = max(max(60, int(12 * (0.8 * len(han(t)) + 2))) for t in texte)
                wavs, sr = model.generate_voice_clone(text=texte, language="Chinese", voice_clone_prompt=prompts[st], max_new_tokens=cap)
                with open(MES, "a", encoding="utf8") as out:
                    for j, w in zip(teil, wavs):
                        zh, n = j["k"].split("|"); key = (j["k"], st)
                        w = np.asarray(w, dtype=np.float32); zahl[key] = zahl.get(key, 0) + 1
                        zu_lang = len(w) / sr >= cap / 12 * 0.95
                        if j["_folge"]:
                            w = schnitt(w, sr, n, j["_folge"][1])
                        row = {"k": j["k"], "stimme": st, "versuch": zahl[key], "folge": j["_folge"][0] if j["_folge"] else None, "zu_lang": zu_lang}
                        if w is None:
                            out.write(json.dumps({**row, "ok": False, "fehler": "kein Verschluss"}, ensure_ascii=False) + "\n"); continue
                        rel = f"{st}/w/{hashlib.sha1(j['k'].encode('utf8')).hexdigest()[:12]}-{zahl[key]}.wav"; pfad = os.path.join(a.out, rel)
                        os.makedirs(os.path.dirname(pfad), exist_ok=True); sf.write(pfad, w, sr, subtype="PCM_16")
                        x16 = P.resample_16k(w, sr)
                        r = sv.evaluate([{"s": han(zh), "n": n}], [x16.astype(np.float32)])[0]
                        form = tonform(x16, st, int(n[-1]) if n[-1].isdigit() else 5) if len(han(zh)) == 1 else None
                        m = messe(pfad, n)
                        ok = r["cls"] in ("gleich", "gleiche_lesung") and bool(r["ton"]) and form is not False and not zu_lang and deutlich(m)
                        out.write(json.dumps({**row, "f": rel, "dauer": round(len(w) / sr, 2), "asr": r["asr"], "cls": r["cls"], "ton": r["ton"],
                                              "form": form, "nasal": m, "ok": ok}, ensure_ascii=False) + "\n")
                        if ok:
                            gut.add(key)
        print("Runde", runde + 1, "fertig,", len(gut), "bestanden", flush=True)
