# momozi-audio

Aussprache für die Lern-App Momozì 2: jedes HSK-Wort (Stufe 1–6) und jeder Lernsatz als eigene MP3-Datei, in einer Frauen- und einer Männerstimme.

**Stimmen seit 15.12.2026:** Frau G (`index.json`) und Mann B (`index-m.json`), erzeugt mit [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) als Stimmklon einer festen Vorlage (`pipeline/qwen3/vorlagen/`). Sie ersetzen Kokoro für alle Wörter, Lernsätze, Gesprächs- und Podcastzeilen und die Stimmprobe. Seit 16.12.2026 auch die 66 Wörter mit mehreren Lesungen (über gleich klingende Zeichen oder Wortpaare); nur 得 děi fehlt in `index-m.json`, dort spielt die App die Frauenstimme. Silben der Silbentabelle verweisen in beiden Stimmen auf das neue Einzelwort, wo es eins gibt; die übrigen sind seit 16.12.2026 eigene Qwen-Aufnahmen über ein Zeichen gleicher Lesung (Frau 420, Mann 390). Die Tabelle spielt je Silbe den 1. Ton; der ist inzwischen bei Frau G für 365, bei Mann B für 336 der 410 Silben in der neuen Stimme, einige davon mit CosyVoice 3 (gleiche Stimmvorlage, Pinyin-Eingabe), wo es kein Zeichen im 1. Ton gibt. Übrige Silben ohne bestandene Fassung sind noch Kokoro und tragen `v`. Verfahren: `VERFAHREN.md`, Abschnitt „Hauptstimmen Frau G und Mann B“.

Die Dateien werden vorab erzeugt; in der App läuft keine KI. Die App lädt `index.json` und spielt die Dateien direkt von GitHub Pages:
`https://biolehrer.github.io/momozi-audio/`

## Inhalt

| Pfad | Inhalt |
|---|---|
| `index.json` | Verzeichnis aller Dateien (Format unten) |
| `hsk1/w/` … `hsk6/w/` | Wörter, je Wort eine Datei, abgelegt in der niedrigsten HSK-Stufe des Wortes |
| `extra/w/` | Zusatzwörter der Lektionen, die in keiner HSK-Liste stehen (Namen, Orte) |
| `hsk1/s/` … `hsk3/s/` | Lernsätze, Gesprächs- und Podcastzeilen, Hörtexte des Abschlusstests, je Satz eine durchgehend gesprochene Datei (nicht zusammengesetzt) |
| `pinyin/` | Silbentabelle: Pinyin-Silben in Ton 1–4, soweit es kein passendes Einzelwort gibt |
| `pipeline/` | Skripte, mit denen alles erzeugt und geprüft wurde |
| `VERFAHREN.md` | Wie und warum jede Datei so erzeugt wird (für neue Wörter und eine spätere zweite Stimme) |

Format: MP3, mono, 64 kbit/s, 24 kHz, Lautstärke angeglichen, 100 ms Stille vorn und etwa 100 ms hinter dem hörbaren Ende.

## index.json

```json
{
  "version": "2026-11-28.1",
  "voice":  { "name": "zf_001", "model": "Kokoro v1.1-zh", "license": "Apache 2.0", "url": "https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh" },
  "voices": { "zf_092": { "name": "zf_092", "model": "Kokoro v1.1-zh", "license": "Apache 2.0", "url": "…" } },
  "words":  { "你好|ni3 hao3": { "f": "hsk1/w/4f60-597d_ni3hao3.mp3", "d": 640 } },
  "sentences": { "h1-l03-s02": { "f": "hsk1/s/h1-l03-s02.mp3", "p": "ni2 hao3 , wo3/jiao4/Ma3 ke4 .", "d": 1830, "t": [[100,520],[600,760]] } }
}
```

- Dateinamen enthalten einen kurzen Inhalts-Hash (`….1a2b3c4d.mp3`). Ändert sich eine Aufnahme, ändert sich ihr Name; die App kann MP3s deshalb dauerhaft zwischenspeichern.
- `words`: Schlüssel = Zeichen|Zahlen-Pinyin (klein, ü als v, neutraler Ton 5). `f` = Datei, `d` = Dauer in ms, `v` nur, wenn eine Ausweichstimme aus `voices` spricht.
- `sentences`: Schlüssel = Satz-ID aus `content/hsk1/sentences.json` der App. `p` = genau der `spoken`-Text, aus dem die Datei erzeugt wurde (passt er nicht mehr zum Satz, gilt die Datei als veraltet). `t` = Start und Ende jedes Wortes in ms, gemessen in Abspielzeit der dekodierten Datei (seit 06.12.2026 einschließlich der 46 ms, die der MP3-Decoder vorn einfügt). Auch die Zeilen der Gespräche und Podcasts stehen hier (IDs `h1-cv…`, `h1-pc…`); `v` = Stimme, wenn nicht die Hauptstimme spricht (Männerrollen: `zm_013`).
- `syllables`: Schlüssel = Silbe klein + Tonziffer (`ma1`, `lv3`, `yue4`) für die Silbentabelle der App. `f`, `d` wie oben; `w` = Quellwort, wenn ein vorhandener Einsilber verwendet wird. `q` nur bei eigenen Dateien: Prüfergebnis der Spracherkennung (`ton` = Silbe mit Ton erkannt, `silbe` = Silbe ohne sicheren Ton, `nur_tonmass` = nicht erkannt, nur nach Tonmaß ausgewählt).

## Männerstimme für Wörter (index-m.json)

Für den Umschalter Frauen-/Männerstimme gibt es die Wörter zusätzlich mit der Männerstimme zm_013 (Kokoro v1.1-zh).
`index.json` verweist darauf mit `"variants": {"m": {"index": "index-m.json", "voice": "zm_013", "version": …, "scope": "words"}}`.
`index-m.json` hat `version`, `voice`, `voices` und `words` im selben Format und mit denselben Schlüsseln wie `index.json`;
die Dateien liegen unter `hsk<n>/m/` und `extra/m/`. Fehlt ein Wort in `index-m.json`, spielt die App die Hauptstimme.
Ausgelassen sind die Wörter, die die Spracherkennung beim Bau nicht sicher verstanden hat (33 von 5.405, fast nur Einsilber).
Seit 01.12.2026 enthält `index-m.json` auch `sentences` (alle Lernsätze h1-l…, gleiches Format und gleiche IDs wie in `index.json`,
Dateien unter `hsk<n>/sm/`), alle 1.671. Die 16, die `build_sentences.py` nicht durch die Spracherkennung bekam, entstanden mit
`pipeline/nachbau_saetze.py` (Einstellungen in `pipeline/nachbau_m.json`, meist mit einem kurzen Vorsatz, der wieder abgeschnitten wird).
Gesprächs- und Podcastzeilen (h1-cv…, h1-pc…) behalten ihre festen Rollen und stehen nur in `index.json`.
`variants.m.scope` nennt die enthaltenen Abschnitte (`words sentences syllables`); die App nimmt nur diese.
Die Silbentabelle der Männerstimme (`syllables` in `index-m.json`, Dateien unter `pinyin-m/`) hat alle 1.640 Silben (eigene Aufnahmen oder Verweise auf Einzelwörter).
Grundsatz: Jede neue Aufnahme entsteht in beiden Stimmen. Erzeugt mit `pipeline/build_index_m.py` (`--saetze <ordner>`).

Für die Hörprobe beim Umschalten haben `index.json` und `index-m.json` je ein Feld
`sample` = `{zh, p, f, d}` mit dem Satz 你好！我会说中文，你呢？ in der jeweiligen Stimme (`pipeline/set_sample.py`).

## Wie die Dateien entstehen

1. Die Aussprache kommt nicht aus einer automatischen Umschrift, sondern aus dem geprüften Pinyin der Wortlisten und Sätze. Daraus wird die Lautschrift für Kokoro direkt gebaut. Bei Sätzen steht der Tonwechsel (3. Ton, 一, 不, neutrale Töne) schon so im Pinyin, wie gesprochen wird; die Pipeline ändert daran nichts.
2. Vor jedes Wort und jeden Satz kommt ein kurzer Anlauf, der an der von Kokoro gemeldeten Lautgrenze wieder abgeschnitten wird. So entfällt der Vorlaut, den das Modell sonst vor den ersten Laut setzt.
3. Wörter: Die KI spricht jedes Wort im Rahmen „念 …“ („lies: …“), Tempo 0,8; das 念 wird an der Lautgrenze abgeschnitten. Einsilber spricht sie zusätzlich mit doppelt so langem Vokalteil (der Anfangskonsonant bleibt normal), damit der Ton hörbar Zeit hat. Die Tonhöhe wird nicht nachträglich verändert.
4. Jede Datei wird nach der MP3-Umwandlung von einer Spracherkennung (SenseVoice) gegengehört. Wird ein Wort nicht sicher erkannt, probiert die Pipeline nacheinander anderes Tempo, einen kurzen Satzrahmen und zuletzt eine Ausweichstimme, und nimmt die am besten erkannte Fassung. Danach hört Whisper alle Wörter ein zweites Mal.
5. Was keine der beiden Erkennungen sicher hört, steht in einer Liste zum Nachhören von Hand.

Neu erzeugen (Python 3.12, CPU genügt):

```
cd pipeline
pip install -r requirements.txt
# SenseVoice: sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17 (GitHub-Release von k2-fsa/sherpa-onnx) nach models/sv
python build_words.py --voice zf_001 --out out --shard 0/4             # je Shard ein Prozess (0/4 … 3/4)
python build_words.py --voice zf_001 --out out --words extra_levels.json
python build_einsilber.py --fest --in out --out out_einsilber --shard 0/4   # Einsilber gedehnt (0/4 … 3/4); Ergebnis über out legen
python build_sentences.py --voice zf_001 --out out <momozi-v2>/content/hsk1/sentences.json
python pruefe_whisper.py --out out && python pruefe_whisper.py --out out --bericht
python build_index.py --out out --repo ..
```

Sätze werden nur neu erzeugt, wenn sich ihr `spoken`-Text geändert hat.

## Lizenz und Nennung

Stimmen: [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (Qwen-Team, Alibaba), Apache-Lizenz 2.0: Frau G und Mann B.
Ältere und übrige Aufnahmen: [Kokoro-82M v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) von hexgrad, Apache-Lizenz 2.0 (`zf_001`, `zm_013` und die Ausweichstimmen, die in den Indizes unter `voices` stehen).
Die Skripte in `pipeline/` stehen ebenfalls unter Apache 2.0.
