"""Vollbestand mit Qwen3-TTS 1.7B Base (Hauptstimmen Frau G und Mann B) auf der Grafikkarte erzeugen.

Liest die Auftragsliste (auftrag.json: Wörter und Sätze je Stimme, Reihenfolge HSK 1, 2, 3, dann der Rest),
spricht jeden Eintrag, hört ihn mit SenseVoice ab und behält den besten Versuch. Einsilber bekommen zusätzlich
eine Tonverlaufsprüfung (Grundfrequenz in Halbtönen zur Stimmlage). Fortsetzbar: Fertiges steht in ergebnis.jsonl
und wird beim nächsten Start übersprungen.

    python produktion.py --auftrag auftrag.json --out <ordner> [--stimme frau-g|mann-b] [--sv <SenseVoice-Ordner>] [--bis 09:00] [--herunterfahren]

Ohne Grafikkarte läuft es auf dem Prozessor (gleiche Genauigkeit, nur langsamer).

Ausgabe: <out>/<stimme>/<w|s>/<name>.wav (16 bit, 24 kHz), <out>/ergebnis.jsonl, <out>/fortschritt.json.
Nichts davon ist schon für die App aufbereitet (Stille, Lautheit, MP3, Index folgen getrennt).
"""
import argparse, datetime, hashlib, json, os, re, sys, time, traceback
import numpy as np, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ki_pruefen as P  # noqa: E402
from asr import SenseVoice  # noqa: E402
from pypinyin import lazy_pinyin, Style  # noqa: E402

REF = "大家好，今天我们学习几个新词。请听好：朋友，喜欢，吃饭。我们一起慢慢读。"
STIMMEN = {"frau-g": (120, 500), "mann-b": (60, 300)}  # Suchbereich der Grundfrequenz
VERSUCHE = {"w": 4, "s": 4}

ap = argparse.ArgumentParser()
ap.add_argument("--auftrag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sv", default=os.path.join(os.path.dirname(HERE), "models", "sv"))
ap.add_argument("--dtype", default="float32")
ap.add_argument("--batch-w", type=int, default=16)
ap.add_argument("--batch-s", type=int, default=8)
ap.add_argument("--bis", help="Uhrzeit (HH:MM), zu der aufgehört wird; fortsetzbar")
ap.add_argument("--herunterfahren", action="store_true", help="Rechner am Ende herunterfahren (Windows)")
ap.add_argument("--stimme", choices=list(STIMMEN), help="nur diese Stimme")
ap.add_argument("--limit", type=int, default=0, help="nur so viele Einträge (zum Ausprobieren)")
a = ap.parse_args()

if os.name == "nt":  # Rechner während des Laufs wach halten, ohne die Energieeinstellungen zu ändern
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

os.makedirs(a.out, exist_ok=True)
ERG, FORT = os.path.join(a.out, "ergebnis.jsonl"), os.path.join(a.out, "fortschritt.json")
done = set()
if os.path.exists(ERG):
    for line in open(ERG, encoding="utf8"):
        r = json.loads(line); done.add((r["k"], r["stimme"]))
jobs = [j for j in json.load(open(a.auftrag, encoding="utf8")) if (j["k"], j["stimme"]) not in done]
if a.stimme:
    jobs = [j for j in jobs if j["stimme"] == a.stimme]
if a.limit:
    jobs = jobs[:a.limit]
ende = None
if a.bis:
    h, m = map(int, a.bis.split(":")); now = datetime.datetime.now()
    ende = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if ende <= now:
        ende += datetime.timedelta(days=1)

model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0" if torch.cuda.is_available() else "cpu",
                                      dtype=getattr(torch, a.dtype), attn_implementation="sdpa")
prompts, median = {}, {}
for st, (lo, hi) in STIMMEN.items():
    vorlage = os.path.join(HERE, "vorlagen", f"{st}.wav")
    prompts[st] = model.create_voice_clone_prompt(ref_audio=vorlage, ref_text=REF)
    import parselmouth
    f = parselmouth.Sound(P.load_16k(vorlage).astype(np.float64), 16000).to_pitch_ac(time_step=0.005, pitch_floor=lo, pitch_ceiling=hi).selected_array["frequency"]
    median[st] = float(np.median(f[f > 0]))
sv = SenseVoice(a.sv)
han = lambda s: re.sub(r"[^一-鿿]", "", s)


def tonform(x16, st, ton):
    """Einsilber: passt der Verlauf zum Ton? Liefert (ok, Messwerte); ok None, wenn nichts messbar ist."""
    import parselmouth
    lo, hi = STIMMEN[st]
    f = parselmouth.Sound(x16.astype(np.float64), 16000).to_pitch_ac(time_step=0.005, pitch_floor=lo, pitch_ceiling=hi).selected_array["frequency"]
    v = f[f > 0]
    if len(v) < 8:
        return None, {}
    s = 12 * np.log2(v / median[st]); q = max(2, len(s) // 8)
    an, en, tief, hoch = s[:q].mean(), s[-q:].mean(), s.min(), s.max()
    m = {"anfang": round(float(an), 1), "ende": round(float(en), 1), "tief": round(float(tief), 1), "hoch": round(float(hoch), 1), "stimmhaft": round(len(v) * 0.005, 2)}
    ok = {1: an > -1.5 and abs(en - an) < 3, 2: en - an > 1.5, 3: tief < -2.5, 4: an - en > 3}.get(ton)
    return (None if ok is None else bool(ok)), m


def pruefe(j, wav, sr, cap_s):
    x16 = P.resample_16k(wav, sr) if sr != 16000 else wav
    d = len(wav) / sr
    if j["typ"] == "w":
        s, n = han(j["zh"]), j["n"]
    else:
        s = han(j["zh"]); n = " ".join(lazy_pinyin(s, style=Style.TONE3, neutral_tone_with_five=True))
    r = sv.evaluate([{"s": s, "n": n}], [x16.astype(np.float32)])[0]
    ok = r["cls"] in ("gleich", "gleiche_lesung") and r["ton"]
    row = {"asr": r["asr"], "cls": r["cls"], "ton": r["ton"], "dauer": round(d, 2)}
    punkte = (3 if r["cls"] == "gleich" else 2 if r["cls"] == "gleiche_lesung" else 0) + 2 * bool(r["ton"])
    if d >= cap_s * 0.95:  # lief bis zur Höchstlänge: verdächtig (endloses Weitersprechen)
        ok, row["zu_lang"] = False, True; punkte -= 5
    if j["typ"] == "w" and len(s) == 1:
        t = int(n.split()[0][-1]) if n.split()[0][-1].isdigit() else 5
        form, m = tonform(x16, j["stimme"], t)
        row["form"] = form; row.update(m)
        if form is False:
            ok = False
        punkte += 1 if form else 0
    row["ok"] = bool(ok)
    return punkte, row


def name(j):
    return hashlib.sha1(j["k"].encode("utf8")).hexdigest()[:12]


def erzeuge(gruppe):
    st, typ = gruppe[0]["stimme"], gruppe[0]["typ"]
    texts = [j["zh"] + "。" if typ == "w" else j["zh"] for j in gruppe]
    caps = [max(60, int(12 * (0.8 * len(han(j["zh"])) + 2))) if typ == "w" else int(12 * (0.5 * len(han(j["zh"])) + 3)) for j in gruppe]
    wavs, sr = model.generate_voice_clone(text=texts, language="Chinese", voice_clone_prompt=prompts[st], max_new_tokens=max(caps))
    return wavs, sr, [c / 12 for c in caps]


start, fertig, total = time.time(), 0, len(jobs)
print(f"{total} Einträge offen, {len(done)} schon fertig", flush=True)
basis = {"w": a.batch_w, "s": a.batch_s}  # sinkt nur bei Speichermangel
bs, einzeln_bis = dict(basis), -1
i = 0
with open(ERG, "a", encoding="utf8") as out:
    while i < len(jobs):
        if ende and datetime.datetime.now() >= ende:
            print("Zeitgrenze erreicht", flush=True); break
        j0 = jobs[i]
        gruppe = [j0]
        while len(gruppe) < bs[j0["typ"]] and i + len(gruppe) < len(jobs) and jobs[i + len(gruppe)]["typ"] == j0["typ"] and jobs[i + len(gruppe)]["stimme"] == j0["stimme"]:
            gruppe.append(jobs[i + len(gruppe)])
        beste = [None] * len(gruppe)
        offen = list(range(len(gruppe)))
        try:
            for versuch in range(VERSUCHE[j0["typ"]]):
                if not offen:
                    break
                sub = [gruppe[k] for k in offen]
                wavs, sr, caps = erzeuge(sub)
                for k, w, cap in zip(offen, wavs, caps):
                    w = np.asarray(w, dtype=np.float32)
                    punkte, row = pruefe(gruppe[k], w, sr, cap)
                    if beste[k] is None or punkte > beste[k][0]:
                        beste[k] = (punkte, row, w, versuch + 1)
                offen = [k for k in offen if not beste[k][1]["ok"]]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs[j0["typ"]] > 1:
                basis[j0["typ"]] = bs[j0["typ"]] = max(1, bs[j0["typ"]] // 2); print("Speicher knapp, Stapel jetzt", bs, flush=True); continue
            raise
        except Exception:
            traceback.print_exc()
            if len(gruppe) > 1 and bs[j0["typ"]] > 1:
                bs[j0["typ"]], einzeln_bis = 1, i + len(gruppe); continue  # einzeln wiederholen, damit ein Problemfall nicht den Stapel mitnimmt
            for j in gruppe:
                out.write(json.dumps({"k": j["k"], "stimme": j["stimme"], "typ": j["typ"], "fehler": traceback.format_exc(limit=1)}, ensure_ascii=False) + "\n")
            i += len(gruppe); out.flush()
            if i >= einzeln_bis: bs = dict(basis)
            continue
        for j, (punkte, row, w, nv) in zip(gruppe, beste):
            rel = os.path.join(j["stimme"], j["typ"], name(j) + ".wav")
            os.makedirs(os.path.dirname(os.path.join(a.out, rel)), exist_ok=True)
            sf.write(os.path.join(a.out, rel), w, sr, subtype="PCM_16")
            out.write(json.dumps({"k": j["k"], "stimme": j["stimme"], "typ": j["typ"], "stufe": j["stufe"], "f": rel.replace(os.sep, "/"),
                                  "versuche": nv, **row, **({"lesung_pruefen": True} if j.get("lesung_pruefen") else {})}, ensure_ascii=False) + "\n")
        out.flush()
        i += len(gruppe); fertig += len(gruppe)
        if i >= einzeln_bis: bs = dict(basis)
        el = time.time() - start
        json.dump({"fertig": fertig + len(done), "gesamt": total + len(done), "pro_stunde": round(fertig / el * 3600),
                   "rest_stunden": round((total - fertig) / max(fertig, 1) * el / 3600, 1), "zuletzt": j0["k"], "stand": datetime.datetime.now().isoformat(timespec="seconds"),
                   "max_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None},
                  open(FORT, "w", encoding="utf8"), ensure_ascii=False)
        if fertig % 200 < len(gruppe):
            print(open(FORT, encoding="utf8").read(), flush=True)

print("fertig", fertig, "in", round((time.time() - start) / 3600, 2), "h", flush=True)
if a.herunterfahren and os.name == "nt":
    os.system('shutdown /s /t 120 /c "Momozi-Aufnahmen fertig. Abbrechen mit: shutdown /a"')
