# momozi-audio

Aussprache für die Lern-App Momozì 2: jedes HSK-Wort (Stufe 1–6) und jeder Lernsatz als eigene MP3-Datei, in einer Frauen- und einer Männerstimme.

**Stimmen:** Frau G (`index.json`, Hauptstimme) und Mann B (`index-m.json`), erzeugt mit [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) als Stimmklon einer festen Vorlage (`pipeline/qwen3/vorlagen/`), einzelne Silben ohne passendes Zeichen mit CosyVoice 3 in derselben Stimme. Alle Wörter, Lernsätze, Gesprächs- und Podcastzeilen, Hörtexte und die Stimmprobe sind in diesen Stimmen; nur 得 děi und die Lernsätze h4-l41-s01 und h4-l41-s11 (播客, das Mann B nicht sauber spricht) fehlen in `index-m.json`, dort spielt die App die Frauenstimme. Die Silbentabelle (`syllables`) verweist auf das Einzelwort, wo es eins gibt, sonst auf eine eigene Aufnahme; jede der 410 Silben hat in beiden Stimmen mindestens einen Ton. Silben, die mit den neuen Stimmen keine bestandene Fassung bekamen, fehlen (seit 17.12.2026 keine Kokoro-Silben mehr; Frau G 1.227, Mann B 1.208 von 1.640). Verfahren: `VERFAHREN.md`, Abschnitt „Hauptstimmen Frau G und Mann B“.

Die Dateien werden vorab erzeugt; in der App läuft keine KI. Die App lädt `index.json` und spielt die Dateien direkt von GitHub Pages:
`https://biolehrer.github.io/momozi-audio/`

## Inhalt

| Pfad | Inhalt |
|---|---|
| `index.json` | Verzeichnis aller Dateien (Format unten) |
| `hsk1/w/` … `hsk6/w/` | Wörter, je Wort eine Datei, abgelegt in der niedrigsten HSK-Stufe des Wortes |
| `extra/w/` | Zusatzwörter der Lektionen, die in keiner HSK-Liste stehen (Namen, Orte) |
| `hsk1/s/` … `hsk3/s/` | Lernsätze, Gesprächs- und Podcastzeilen, Hörtexte des Abschlusstests, je Satz eine durchgehend gesprochene Datei (nicht zusammengesetzt) |
| `pinyin/`, `pinyin-m/` | Silbentabelle: Pinyin-Silben mit Ton, soweit es kein passendes Einzelwort gibt |
| `pipeline/` | Skripte, mit denen alles erzeugt und geprüft wurde |
| `VERFAHREN.md` | Wie und warum jede Datei so erzeugt wird (für neue Wörter und eine spätere zweite Stimme) |

Format: MP3, mono, 64 kbit/s, 24 kHz, Lautstärke angeglichen, 100 ms Stille vorn und etwa 100 ms hinter dem hörbaren Ende.

## index.json

```json
{
  "version": "2026-12-17.3",
  "voice":  { "name": "frau-g", "model": "Qwen3-TTS 1.7B Base (Stimmklon)", "license": "Apache 2.0", "url": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base" },
  "voices": { "mann-b": { "name": "mann-b", "model": "Qwen3-TTS 1.7B Base (Stimmklon)", "license": "Apache 2.0", "url": "…" } },
  "variants": { "m": { "index": "index-m.json", "voice": "mann-b", "version": "2026-12-17.3", "scope": "words sentences syllables" } },
  "words":  { "你好|ni3 hao3": { "f": "hsk1/w/4f60-597d_ni3hao3.1a2b3c4d.mp3", "d": 640 } },
  "sentences": { "h1-l03-s02": { "f": "hsk1/s/h1-l03-s02.5e6f7a8b.mp3", "p": "ni2 hao3 , wo3/jiao4/Ma3 ke4 .", "d": 1830, "t": [[100,520],[600,760]] } },
  "syllables": { "ma1": { "f": "hsk1/w/5988_ma1.9c0d1e2f.mp3", "d": 520, "w": "妈|ma1" } }
}
```

- Dateinamen enthalten einen kurzen Inhalts-Hash (`….1a2b3c4d.mp3`). Ändert sich eine Aufnahme, ändert sich ihr Name; die App kann MP3s deshalb dauerhaft zwischenspeichern.
- `words`: Schlüssel = Zeichen|Zahlen-Pinyin (klein, ü als v, neutraler Ton 5). `f` = Datei, `d` = Dauer in ms, `v` nur, wenn eine Ausweichstimme aus `voices` spricht.
- `sentences`: Schlüssel = Satz-ID aus `content/hsk1/sentences.json` der App. `p` = genau der `spoken`-Text, aus dem die Datei erzeugt wurde (passt er nicht mehr zum Satz, gilt die Datei als veraltet). `t` = Start und Ende jedes Wortes in ms, gemessen in Abspielzeit der dekodierten Datei (seit 06.12.2026 einschließlich der 46 ms, die der MP3-Decoder vorn einfügt). Auch die Zeilen der Gespräche und Podcasts stehen hier (IDs `h1-cv…`, `h1-pc…`); `v` = Stimme, wenn nicht die Hauptstimme spricht (Männerrollen: `mann-b`).
- `syllables`: Schlüssel = Silbe klein + Tonziffer (`ma1`, `lv3`, `yue4`) für die Silbentabelle der App. `f`, `d` wie oben; `w` = Quellwort, wenn ein vorhandener Einsilber verwendet wird. `q` nur bei eigenen Dateien: Prüfergebnis der Spracherkennung (`ton` = Silbe mit Ton erkannt, `silbe` = Silbe ohne sicheren Ton, `nur_tonmass` = nicht erkannt, nur nach Tonmaß ausgewählt).

## Männerstimme (index-m.json)

`index.json` verweist mit `variants.m` auf `index-m.json` (Stimme `mann-b`). Dort stehen `version`, `voice`, `voices`, `words`, `sentences` (Lernsätze, gleiche IDs) und `syllables` im selben Format; die Dateien liegen unter `hsk<n>/m/`, `hsk<n>/sm/`, `extra/m/` und `pinyin-m/`. `variants.m.scope` nennt die enthaltenen Abschnitte; die App nimmt nur diese. Fehlt ein Eintrag, spielt die App die Hauptstimme. Gesprächs- und Podcastzeilen behalten ihre festen Rollen und stehen nur in `index.json`. Grundsatz: Jede neue Aufnahme entsteht in beiden Stimmen.

Für die Hörprobe beim Umschalten haben `index.json` und `index-m.json` je ein Feld
`sample` = `{zh, p, f, d}` mit dem Satz 你好！我会说中文，你呢？ in der jeweiligen Stimme (`pipeline/set_sample.py`).

## Wie die Dateien entstehen

Die Aussprache kommt nicht aus einer automatischen Umschrift, sondern aus dem geprüften Pinyin der Wortlisten und Sätze (bei Sätzen der `spoken`-Text, Tonwechsel schon so, wie gesprochen wird). Jede Datei wird nach der MP3-Umwandlung von einer Spracherkennung gegengehört; was nicht besteht, kommt nicht in den Index. Ablauf, Prüfstufen und Werkzeuge (`pipeline/qwen3/`, für Nachzügler `nachtrag.py`): `VERFAHREN.md`. Die älteren Kokoro-Skripte in `pipeline/` (Stimmen `zf_001`, `zm_013`) sind nur noch Geschichte: Keine Datei im Index stammt mehr von Kokoro.

Ersetzte Dateien bleiben 30 Tage liegen (`veraltet.json`), weil eine App mit älterem Index sie noch abspielen kann.

## Lizenz und Nennung

Stimmen: [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (Qwen-Team, Alibaba), Apache-Lizenz 2.0: Frau G und Mann B.
Frühere Aufnahmen (bis 17.12.2026, nur noch in `veraltet.json`): [Kokoro-82M v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) von hexgrad, Apache-Lizenz 2.0.
Die Skripte in `pipeline/` stehen ebenfalls unter Apache 2.0.
