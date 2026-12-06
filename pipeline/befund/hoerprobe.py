"""Hörprobe alt -> neu als eine MP3: je Eintrag alte Fassung, 0,7 s Pause, neue Fassung, 1,6 s Pause.
  python hoerprobe.py ziel.mp3 alt1.mp3 neu1.mp3 [alt2.mp3 neu2.mp3 ...]"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).parent))
from lib import decode, SR


def main():
    out, files = sys.argv[1], sys.argv[2:]
    parts = []
    for i, f in enumerate(files):
        parts.append(decode(Path(f).read_bytes()).astype(np.float32))
        parts.append(np.zeros(int(SR * (0.7 if i % 2 == 0 else 1.6)), np.float32))
    y = np.concatenate(parts)
    with tempfile.TemporaryDirectory() as td:
        w = Path(td) / 'x.wav'; sf.write(w, y, SR)
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', str(w), '-b:a', '96k', out], check=True)


if __name__ == '__main__':
    main()
