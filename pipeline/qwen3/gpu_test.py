"""Probe: Qwen3-TTS 1.7B Base in voller Genauigkeit (float32) auf der Grafikkarte.

Klont die beiden Hauptstimmen aus ihren Vorlagen und spricht dieselben 10 Wörter und 3 Sätze
wie die Hörprobe vom 14.12.2026. Gibt Zeit je Aufnahme und den höchsten Grafikspeicher aus.

    python gpu_test.py --out <ordner> [--dtype float32|float16]
"""
import argparse, json, os, time
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

REF = "大家好，今天我们学习几个新词。请听好：朋友，喜欢，吃饭。我们一起慢慢读。"
ITEMS = [("hao", "好"), ("shui", "水"), ("shu", "书"), ("qu", "去"), ("lai", "来"), ("ren", "人"),
         ("xiexie", "谢谢"), ("laoshi", "老师"), ("piaoliang", "漂亮"), ("renshi", "认识"),
         ("s1", "你好！我会说中文，你呢？"), ("s2", "我不是中国人，我是德国人。"), ("s3", "平时中午浩然在办公室睡一会儿。")]
HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--dtype", default="float32")
a = ap.parse_args()
dtype = getattr(torch, a.dtype)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=dtype, attn_implementation="sdpa")
log = {"gpu": torch.cuda.get_device_name(0), "dtype": a.dtype, "laden_s": round(time.time() - t0, 1), "aufnahmen": []}
print(log, flush=True)
for stimme in ("frau-g", "mann-b"):
    p = m.create_voice_clone_prompt(ref_audio=os.path.join(HERE, "vorlagen", f"{stimme}.wav"), ref_text=REF)
    od = os.path.join(a.out, stimme); os.makedirs(od, exist_ok=True)
    for key, zh in ITEMS:
        word = len(zh) <= 3
        t = time.time()
        w, sr = m.generate_voice_clone(text=zh + "。" if word else zh, language="Chinese", voice_clone_prompt=p, max_new_tokens=90 if word else 200)
        torch.cuda.synchronize()
        sf.write(os.path.join(od, f"{key}.wav"), w[0], sr)
        r = {"stimme": stimme, "key": key, "s": round(time.time() - t, 2), "audio_s": round(len(w[0]) / sr, 2)}
        log["aufnahmen"].append(r); print(r, flush=True)
log["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(log, open(os.path.join(a.out, "log.json"), "w"), ensure_ascii=False, indent=1)
print("max_gpu_gb", log["max_gpu_gb"])
