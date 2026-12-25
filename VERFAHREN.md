# Wie die Aufnahmen entstehen (Verfahren, Stand 15.12.2026)

Diese Datei hält fest, **wie** jede Datei erzeugt wurde und **warum**, damit neue Wörter später genauso klingen und eine zweite Stimme auf demselben Weg entstehen kann. Alle Entscheidungen beruhen auf Hörvergleichen mit dem Projektinhaber (drei Blindtests und zwei Vorher-nachher-Proben) und auf Messungen.

## Grundsätze

- Seit 15.12.2026 sprechen Frau G und Mann B (Qwen3-TTS, letzter Abschnitt); die Abschnitte davor beschreiben die Kokoro-Aufnahmen, die noch als Ausweich- und Silbenaufnahmen im Bestand sind.
- **Eine KI-Stimme für alles** (Kokoro v1.1-zh, `zf_001`), keine echten Aufnahmen beigemischt. Lieber viel Feinschliff an der KI-Stimme als ein Klangbruch zwischen Stimmen.
- **Aussprache aus geprüftem Pinyin**, nicht aus einer automatischen Umschrift: `ki_aussprache.pinyin_to_phonemes` baut die Kokoro-Lautschrift direkt aus Zahlen-Pinyin. Bei Sätzen steht der Tonwechsel (3. Ton, 一, 不, neutrale Töne) schon so im `spoken`-Text, wie gesprochen wird; die Pipeline ändert daran nichts.
- **Keine Nachbearbeitung der Tonhöhe.** Nachträglich geformte Tonverläufe (PSOLA, `tonform.reshape`) klangen künstlich und rauschend (人 „verzweifelt“) und wurden verworfen. Alles, was den Klang ändert, geschieht im Modell selbst: Rahmen, Tempo, Tempo je Laut.
- **Keine Klangfilter:** kein EQ, Hall, Kompressor, Resampling. Gemessen ohne Nutzen.
- **Jede Datei wird nach der MP3-Umwandlung gegengehört** (SenseVoice, `asr.py`). Bewertet werden genau die Bytes, die gespeichert werden.

## Wörter (`build_words.py`)

1. **Rahmen „念 …“** (Lautschrift von `nian4` vor dem Wort): Die KI liest das Wort wie eine Lehrerin vor. Allein gesprochen klingen Einsilber bei Kokoro gehetzt und abgehackt. Das 念 wird an der von Kokoro gemeldeten Lautgrenze abgeschnitten.
2. **Tempo 0,8**, Ausklang **260 ms** nach dem letzten Laut, dann Schnitt.
3. Gelingt das nicht sicher (SenseVoice hört das Wort nicht genau oder nicht mit richtigem Ton), probiert die Pipeline der Reihe nach: 念 mit 0,85/220 ms und 0,9/200 ms → Komma/„…“/„;“ als Anlauf mit 0,8–1,1 → Satzrahmen (我说, 这是, das Wort doppelt) → zuletzt Ausweichstimmen (`zf_092`, `zm_009`, `zf_007`; in `index.json` unter `voices`).
4. **Schnitt am Wortanfang:** Reibelaute (f s sh x c ch q z zh j h) 2 ms vor Einsetzen des Rauschens; b p d t g k im Verschluss; sonst 10 ms vor der Lautgrenze; ohne Anfangskonsonant zusätzlich 25 ms weich einblenden.

## Einsilber (`build_einsilber.py --fest`)

Für alle einsilbigen Wörter der Hauptstimme mit Ton 1–4 zusätzlich:

- **Vokalteil gedehnt im Modell:** Kokoro nimmt ein Tempo je Laut (`speed` als Tensor). Nur die Laute nach dem Anfangskonsonanten (Vokal, Nasal, Tonzeichen) bekommen Tempo/2 („Dehnung 2,0“), der Konsonant bleibt normal. Dadurch hat der Ton Zeit, hörbar zu werden; KI-Einsilber hatten vorher einen etwa halb so langen Silbenkern wie eine echte Sprecherin (0,15 s statt 0,28–0,38 s).
  Ganze Silben zu dehnen (auch den Konsonanten) zerstört das Wort.
- **Feste Reihenfolge:** 念/0,8/Dehnung 2,0 → 念/0,85/2,0 → 念/0,8/1,5 → 念/0,85/1,5. Es gilt die erste Fassung, die SenseVoice sicher hört, sonst bleibt die Datei aus `build_words.py`.
- Ergebnis 29.11.2026: 663 voll gedehnt, 204 mit 1,5, 155 unverändert (von 1022).
- **Ausnahme 人 (ren2):** Gedehnt verwäscht das n am Ende und klingt klagend. 人 behält die Fassung des alten Verfahrens (Komma-Anlauf, Tempo 0,9). Bei neuen Wörtern mit Nasal am Ende (-n, -ng) die gedehnte Fassung besonders kritisch anhören.
- Eine automatische Auswahl nach gemessenem Tonverlauf (Abstand zum Medianverlauf einer echten Sprecherin, `tonform.TEMPLATE`, ohne `--fest`) widersprach dem Gehör: Sie bestrafte gerade die gedehnten 4. Töne. Sie bleibt nur als Messwert im Protokoll.

## Deutlicherer Tonverlauf bei Einsilbern (`build_ton.py`)

Danach, für alle Einsilber außer 人, eine Auswahl nach gemessenem Ton (Hörproben 29./30.11.2026, vom Projektinhaber freigegeben):

- **Fassungen:** Rahmen 念 nian4 / 说 shuo1 / 读 du2 / 写 xie3 × Tempo 0,8/0,85 × Dehnung 1,3/1,5/1,7/2,0. Jede Fassung muss von SenseVoice sicher gehört werden.
- **Tonmaß** (Halbtöne, Tonhöhe über die Silbe): 2. Ton = Ende − Tiefpunkt; 4. Ton = Hochpunkt − Ende; 1. Ton = −(Spanne) − |Ende − Anfang|; 3. Ton = Anstieg nach dem Tiefpunkt + min(Abfall davor, 2), nur wenn der Anstieg ≥ 1,5 ist (sonst klingt er wie ein 4. Ton).
- Genommen wird die Fassung mit dem besten Maß, wenn sie mindestens 0,5 besser ist als die bisherige. Sprünge über 2,5 Halbtöne zwischen Messpunkten gelten als Messfehler.
- 3. Ton nur mit Dehnung ≥ 1,5 (kürzere ließen das Ende abbrechen, z. B. 水, 很). 1. Ton nie kürzer als die bisherige Datei.
- **Anlaut-Schutz:** Bei stimmlosem Anfang (f s sh x c ch q z zh j h p t k) wird eine Fassung verworfen, deren Reibelaut mehr als 3 dB leiser ist als bisher (sonst verschwindet z. B. das h). Das h ist bei Kokoro ohnehin leise; lauter wird es als k gehört.
- Ergebnis: 2./4. Ton 475 Wörter, 1./3. Ton 124 Wörter (fast alle 3. Ton) geändert.
- **Silben ohne Anfangskonsonanten** (w, y, reine Vokale, `--vokal --nurton`): Wird hier der Vokal gedehnt, zieht er sich in ein „a“ (我 klang wie „woa“). Deshalb wird nur die Tonziffer gedehnt (Dehnung 2,5), der Vokal bleibt im normalen Tempo. Feste Reihenfolge nach Hörprobe vom 30.11.2026 (我, Fassung B): 跟 gen1/0,85 → gen1/0,8 → 说/0,85 → gen1/0,85 mit 2,0. Es gilt die erste sicher gehörte Fassung, deren Tonmaß nicht schlechter ist als bisher. Ergebnis: 26 von 100 geändert, vor allem 2. Ton.

## Deutlicherer Tonverlauf bei Mehrsilbern (`build_mehrsilber.py`, `tonmass.py`)

Für alle Mehrsilber der Hauptstimme aus dem 念-Rahmen (Hörprobe 30.11.2026, freigegeben):

- **Tonmaß je Silbe:** Kokoro meldet die Lautgrenzen (`ki_aussprache.LAST_SYLLABLES`), daraus der Tonverlauf jeder Silbe. Gewertet werden Silben im 2. und 4. Ton sowie ein 3. Ton am Wortende (mit Anstieg, wie bei den Einsilbern); 1. Ton, neutraler Ton und 3. Ton mitten im Wort (Halbton) nicht.
- **Fassungen:** 念/说/读 × Tempo 0,8/0,85 × Dehnung 1,0/1,15/1,3 (11 Kombinationen). Ersetzt wird nur, wenn eine sicher gehörte Fassung mindestens 0,3 besser ist als 念/0,8 ohne Dehnung.
- **Keine Dehnung bei Wörtern, die auf -uo, -o oder -e enden** (`--ohne-dehnung`): Gedehnt hängt Kokoro dort einen Nachlaut an (中国, 苹果 klangen wie „guoa“).
- Anlaut-Schutz wie bei den Einsilbern.
- Ergebnis: 1.372 von 3.264 Mehrsilbern geändert.

## Silbentabelle für „Pinyin üben“ (`build_silben.py`)

Alle 410 Silben aus `pipeline/silben-tabelle.txt` (wie in der App, ohne m, n, ng, hm, hng, lo, yo, cei) in Ton 1–4, also 1.640 Einträge im Abschnitt `syllables` von `index.json`:

- **Schlüssel:** Silbe klein + Tonziffer, ü als v nur dort, wo Punkte geschrieben werden (`lv3`, `nve4`, aber `ju2`, `yue4`). Wert `{f, d}`, bei Verweisen zusätzlich `w` = Quellwort.
- **Vorhandene Einsilber:** Gibt es ein Wort der Hauptstimme mit genau dieser Silbe (z. B. 我|wo3), verweist der Eintrag auf dessen Datei (687 Einträge, `build_index.py` hält die Verweise aktuell).
- **Übrige 953:** eigene Dateien in `pinyin/`, gebaut wie die Einsilber (Rahmen + Dehnung, Auswahl nach Tonmaß); Silben ohne Anfangskonsonant (a, e, o, w, y) nur mit gedehnter Tonziffer.
- **Prüfung:** SenseVoice muss die Silbe mit Ton hören („ton“, 292), sonst die gleiche Silbe ohne Ton („silbe“, 399), sonst gilt das beste Tonmaß („nur_tonmass“, 262, meist seltene Silben wie kei, nou, rua, für die es kaum Zeichen gibt). Protokoll je Silbe in `silben.*.jsonl` des Arbeitsordners.

## Sätze (`build_sentences.py`)

- Je Satz **eine durchgehend gesprochene Datei**, nie aus Wörtern zusammengesetzt.
- **Komma als Anlauf**, Schnitt genau am ersten Laut (sonst setzt Kokoro einen Vorlaut, gehört als 一/你/不).
- **Tempo 0,85** (ruhiger klang natürlicher, Hörprobe 29.11.2026), dann 0,8/0,9/0,95 und ohne Anlauf als Ausweichfassungen.
- **Schnitt 260 ms nach dem letzten Laut** (vor dem Schlusszeichen), 40 ms ausblenden.
- **Keine Dehnung**, auch nicht der letzten Silbe: Schon ×1,15 erzeugt ein Nachhauchen, das SenseVoice als zusätzliches 我/了/哦 hört.
- Prüfung: SenseVoice-Text gleich dem Satz (2) oder gleiche Silben mit gleichen Tönen nach pypinyin (1), Füllsilben am Ende und 儿 ignoriert. Was nicht passt, steht in `sentences-kontrolle.tsv` zum Nachhören.
- `p` in `index.json` = genau der `spoken`-Text; ändert er sich in der App, wird nur dieser Satz neu erzeugt.

## Gespräche und Podcasts (`build_sentences.py`)

Je Zeile eine Satzdatei wie bei den Lernsätzen. Frauenrollen (Lena, Xinyi) spricht die Hauptstimme zf_001, Männerrollen spricht **zm_013**. Bio hat sie am 30.11.2026 aus sechs Kandidaten gewählt („klingt am wenigsten nach KI“); zm_009 war ihm zu behaucht (Messung `eval/maenner.py`: Harmonie-Rausch-Verhältnis 8,8 dB gegenüber 14,6 bei zf_001, zm_013 11,7). Die Zeilen werden nach Stimme getrennt erzeugt (`--voice`), im Index steht bei den Männerzeilen `v`. Ausweichstimmen für Wörter der Männerstimme sind nur Männerstimmen (`OTHER_M` in `build_words.py`).

## Gemeinsame Nachbearbeitung (alle Dateien, `ki_aussprache.tidy` / `to_mp3`)

4 ms ein-, 40 ms ausblenden · ein fester Lautstärkefaktor auf RMS 0,11 (Spitze ≤ 0,95) · 100 ms Stille vorn und hinten (seit 06.12.2026 hinten etwa 100 ms nach dem hörbaren Ende, siehe Nachbesserung) · 16 Bit · MP3 mono 24 kHz, 64 kbit/s konstant, LAME-Qualität 2 (lameenc).

## Dateinamen und Ersetzen

- Jede Datei heißt `<name>.<8 Zeichen SHA-1 des Inhalts>.mp3` (seit 29.11.2026). Die App speichert MP3s dauerhaft (CacheFirst) und erkennt neue Aufnahmen nur am neuen Namen.
- Ersetzte Dateien bleiben 30 Tage liegen (`veraltet.json`), weil die App den Index nur beim Start lädt und bei langsamem Netz einen gespeicherten älteren nimmt. `build_index.py` erledigt beides.

## Neue Wörter nachliefern

1. Wort mit Pinyin in `pipeline/extra_levels.json` (oder HSK-Liste) eintragen.
2. `python build_words.py --voice zf_001 --out out --words extra_levels.json`
3. Ist es ein Einsilber: `python build_einsilber.py --fest --in out --out out_einsilber` und die Datei aus `out_einsilber` übernehmen.
4. `python build_index.py --out <ordner> --repo ..` – bestehende Einträge bleiben erhalten.
5. Neue Sätze: `python build_sentences.py --voice zf_001 --out out <momozi-v2>/content/hsk1/sentences.json` (erzeugt nur geänderte/neue).

## Männerstimme zm_013 (seit 01.12.2026 fester Teil der Pipeline)

Grundsatz (Projektinhaber, 01.12.2026): Jede Aufnahme entsteht in beiden Stimmen, damit der Umschalter in der App für alles gilt.
Ausnahme: Gesprächs- und Podcastzeilen haben feste Rollen (Frau zf_001, Mann zm_013) und gibt es nur einmal.

- **Wörter:** `build_words.py --voice zm_013 --out out_m` (Ausweichstimmen `OTHER_M`), dann derselbe Feinschliff wie bei zf_001,
  jeweils mit `--voice zm_013`: `build_einsilber.py --fest`, `build_ton.py --toene 1234 --ohne-vokal`, `build_ton.py --vokal --nurton`,
  `build_mehrsilber.py --auto-dehnung` (Wörter auf -uo/-o/-e ohne Dehnung). `build_ton.py`/`build_mehrsilber.py` lesen mit `--index index-m.json`.
  Ablauf zusammengefasst in `run_mf.sh` des Arbeitsordners, Zwischenstand in einem Arbeits-Repo (nicht live).
- **Übernehmen:** `build_index_m.py` (Wörter aus `words*.jsonl` bzw. `--glob 'einsilber*.jsonl'`, Sätze mit `--saetze`) und
  `ueber_m.py` (Ergebnisse von `build_ton.py`/`build_mehrsilber.py`). Nur sicher erkannte Aufnahmen kommen in `index-m.json`;
  fehlt eine, spielt die App die Hauptstimme.
- **Sätze:** `build_sentences.py --voice zm_013` mit denselben Satzdateien wie für zf_001.
- Einsilber-Ergebnis 01.12.2026: 547 von 970 gedehnt, 423 unverändert (die Männerstimme wird gedehnt seltener sicher erkannt);
  `build_ton.py` änderte 387, `--nurton` 11. 人 bekommt hier die gedehnte Fassung (vom Projektinhaber im Hörtest nicht beanstandet).
- Hörproben immer mit Pinyin der Wörter in der Reihenfolge der Datei.
- **Zurückgenommen am 01.12.2026:** Der Einsilber-Feinschliff der Männerstimme klang bei mehreren Wörtern schlechter
  (卖 angehängtes i, 人 deutsches r, 热 Hauch am Ende, 零 Pause im Wort, 是/书 wie 3. Ton). Ursache: Die Tonmessung
  (`tonform.core_interval` 110–520 Hz, `tonmass` 120–500 Hz) ist auf die Frauenstimme eingestellt; die Männerstimme liegt um 110 Hz,
  ihre Tonhöhe wird darum oft gar nicht oder falsch gemessen, und die Auswahl nach Tonmaß war für sie wertlos. Live sind wieder die
  ungedehnten Fassungen aus `build_words.py`; nur die 8 vorher unsicheren Wörter behalten ihre neue Fassung (vom Projektinhaber gelobt).
  Vor einem neuen Versuch: Tonhöhenbereich je Stimme (z. B. 60–300 Hz für zm_013), Dehnung vorsichtiger, Hörprobe vor dem Übernehmen.
- **Zweiter Versuch (01.12.2026, übernommen):** `TON_F0=60,300 TON_SPRUNG=4 TON_NACHLAUF=1 build_ton.py --voice zm_013 --index <ungedehnter Index>
  --toene 1234 --ohne-vokal --max-dehnung 1.5`. `TON_NACHLAUF` verwirft Fassungen im 1./4. Ton, deren Tonhöhe am Ende durch Hauch oder
  nachklingenden Vokal wieder steigt (是 klang so wie ein 3. Ton). Fassungen jetzt auch mit Dehnung 1,0/1,15. Ergebnis: 568 Einsilber geändert,
  im Hörtest alle etwas besser, 到 dào schlechter (bleibt alt). Für zf_001 gelten weiter die Standardwerte (110–520 Hz, Sprung 2,5).
- **Mehrsilber Männerstimme (01.12.2026):** `TON_F0=60,300 build_mehrsilber.py --voice zm_013 --auto-dehnung`, 116 von 657 Wörtern mit besserem Tonmaß.
  Hörprobe: Wörter mit neutralem Ton am Ende (个子, 舌头, 橙子, 胡子, 不好意思) und mit ü (旅游) klangen rauschend, flatternd oder wackelig.
  Übernommen wurden darum nur die 73 ohne neutralen Ton, ohne ü und ohne Dehnung (Tempo/Rahmen geändert).
  Offen: Männer-Zweisilber mit 1. Ton am Ende sacken oft ab (wie 3. Ton); `build_mehrsilber.py` wertet den 1. Ton nicht. Abnahme dafür mit
  `scripts/speech/tone-pairs.ts` aus momozi-v2.

## Zweite Stimme: ursprüngliche Notizen

- Kandidat bisher `zm_009`. Vorher wie bei `zf_001` einen Blindtest mit einigen Wörtern und Sätzen machen.
- Werte, die stimmabhängig sein können und neu geprüft werden müssen: Tempo (Männerstimmen sprechen bei Kokoro oft anders schnell), Dehnungsfaktor der Einsilber, Ausklang. Die Reihenfolge der Versuche und die Prüfung bleiben gleich.
- `tonform.py`/`build_einsilber.py` (ohne `--fest`) messen mit einer mittleren Tonhöhe der Stimme (`REF_HZ` = 235,8 Hz für `zf_001`); für eine andere Stimme neu bestimmen.
- Ablage dann z. B. unter `m/` mit eigenem Index-Eintrag, damit die App umschalten kann.

## Silbentabelle der Männerstimme (5.12.2026)

`TON_F0=60,300 TON_SPRUNG=4 TON_NACHLAUF=1 build_silben.py --voice zm_013 --alle --max-dehnung 1.5`, danach alle nur nach Tonmaß gewählten Silben mit
Dehnung ≥ 1,5 noch einmal mit `--max-dehnung 1.15` (ohne gedehnte Tonziffer): Stark gedehnt hängte die Männerstimme ein „yie“ oder „h“ an (mà, é, wù, yú).
Silben im 3. Ton behalten die Dehnung 1,5, sonst bricht der Ton ab. Ergebnis 1.640 Silben, im Hörtest vom Projektinhaber freigegeben.

## Nachbesserung nach dem Audio-Prüfbericht (06.12.2026, `pipeline/befund/`)

Ein externer Prüfbericht hat alle Aufnahmen gemessen (Tonhöhe, Laute, Brummen, Stille). Behoben wurde alles in einem Durchgang, wieder **ohne Tonformung**: Neue Fassungen entstehen nur im Modell (Rahmen, Tempo, Tempo je Laut) und werden ausgewählt, nicht nachbearbeitet.

- **Gleich neu erzeugen, einmal kodieren** (`match.py`): Kokoro würfelt nur wenig (Rauschquelle im Decoder). Mit den ursprünglichen Einstellungen entsteht fast dieselbe Fassung (Korrelation ≥ 0,95 nach der MP3-Umwandlung). So lässt sich eine bestehende Aufnahme aus dem Roh-Audio neu schneiden, ohne die MP3 ein zweites Mal zu kodieren. Gesucht wird über die Länge: Die Lautdauern hängen vom Tempo nur über eine Division ab, deshalb genügt ein Prädiktor-Lauf je Rahmen (`lib.predict` speichert die Rohdauern). Findet sich keine gleiche Fassung, wird die alte MP3 dekodiert, bearbeitet und neu kodiert (im Protokoll `umkodiert`).
- **Brummen vor stimmlosen Anlauten** (`hum.py`, Frauenstimme): Vor p/t/k und den Reibelauten f/s/x/c/q/z/zh/j setzte die Stimme oft einen tiefen, stimmhaften Ansatz (unter 700 Hz, bis 50 ms). Der Anfang des Lauts wird am Anteil über 2 kHz erkannt; geschnitten wird 2 ms davor. Bleibt im Reibegeräusch selbst ein tiefer Anteil, filtert ein Hochpass (900 Hz) höchstens die ersten 30 ms, nur solange der tiefe Anteil überwiegt. Nicht bei b/d/g, deren kurzer Stimmansatz natürlich ist. Das ist der einzige Filter in der Pipeline und wirkt nur auf diesen Konsonanten.
- **Halber 3. Ton am Satzanfang** (Frauenstimme, Sätze): Ohne Bezug beginnt zf_001 einen Satz mit 3. Ton zu hoch (哪个 wurde als 那个 gehört, 椅子 als 一字). Mit „我说，“ als Anlauf statt des Kommas liegt die erste Silbe 1,5–4 Halbtöne tiefer; der Anlauf wird wie immer am ersten Laut abgeschnitten. Übernommen, wenn die Erkennung den Satz genau hört und die erste Silbe tiefer liegt.
- **Pausen an Satzzeichen in einer Zeile:** Innerhalb einer Datei lagen nach Komma und Fragezeichen oft unter 50 ms. Eingefügt wird Stille an der leisesten Stelle bis Komma/Strichpunkt/Doppelpunkt 180 ms, Punkt/Frage-/Ausrufezeichen 350 ms (5 ms ein- und ausgeblendet); die Wortzeiten `t` rücken mit.
- **1. Ton am Wortende** (Männerstimme, Mehrsilber): Als letztes Wort eines Satzes lässt zm_013 den 1. Ton absacken (老师, 北京). Die Wörter werden darum mit einer Folgesilbe gesprochen (他, 吧 oder 可以) und 30 ms nach dem Wortende im Verschluss der Folgesilbe geschnitten (15 ms ausblenden). Derselbe Weg hilft beim **neutralen Ton am Wortende** (漂亮, 个子): Im Satz ist er kurz und tief, am Satzende gedehnt und steigend. Dazu kommen Fassungen, in denen nur die leichte Silbe schneller gesprochen wird (Tempo ×1,25–1,8). **Hörprobe 06.12.2026:** So geschnitten klingt der lange 1. Ton am Wortende zu kurz (老师, 手机), bei 漂亮 fehlte das ng. Diese 142 Fassungen sind zurückgestellt (alte Fassung bleibt), bis die letzte Silbe ihre Länge behält und der Schnitt sicher in der Verschlusspause der Folgesilbe liegt. **Zweiter Durchgang (`tail2.py`, `job_tail.py`):** Die Laute der letzten Silbe (ohne Tonziffer) werden 2,5- bis 3-mal langsamer gesprochen, beim 1. Ton muss die letzte Silbe mindestens so lang klingen wie die erste (老师 shī jetzt etwa 300 ms statt 200 ms); geschnitten wird am Beginn der Verschlusspause von 他 (erster 5-ms-Rahmen unter −35 dB nach dem Wortende), 12 ms ausgeblendet. Leichter Ton am Ende ohne Dehnung. 122 von 141 Wörtern bestanden Regeln und Erkennung. **人 rén (Frau):** Die erste neue Fassung rauschte im Hörtest am r. Extra-Durchgang mit 288 Fassungen (sechs Rahmen, Tempo 0,8–0,9, Dehnung 1,3–2,5, je zweimal), gefiltert nach Tonregeln und Erkennung, sortiert nach Harmonizität im r-Teil; aus den drei klarsten hat Bio am 06.12.2026 Fassung A gewählt (Rahmen 看, Tempo 0,9, Dehnung 2,0). **Weitere r-Wörter** (`r_lauf.py`, gleiches Verfahren, Rahmen 看/念/说/读/写, Tempo 0,8–0,9): Von 15 häufigen r-Wörtern hatten 9 eine Fassung mit klarerem r. In der Hörprobe klangen die alten Fassungen alle solide; 热, 认真 und 虽然 bleiben alt, 认识, 家人, 热情, 如果, 然后 und 当然 bekommen die neue (Index 2026-12-06.7). 日, 肉 und 让 hatten keine klarere Fassung, 生日, 星期日 und 容易 keine, die Regeln und Erkennung zugleich bestand. Gut angekommen sind dagegen die schnellere leichte Silbe (喜欢, 衣服) und die Einsilber (脸, 没).
- **Töne der Einzelwörter** (`tone.py`, `job_ton.py`): Fassungen in fester Reihenfolge, je Fassung mit Praat gemessen (10 Punkte je Silbe, Halbtöne zur Stimmmitte, erste 15 % ausgelassen, letzte Silbe nur bis zum Ende der Stimme) und gegen Mindestregeln geprüft: 1. Ton fällt höchstens 2,5 HT, sackt am Wortende höchstens 2 HT, steigt höchstens 3 HT und schwankt höchstens 4,5 HT; 2. Ton steigt mindestens 2,5 HT und fällt vorher höchstens 4 HT; voller 3. Ton beginnt höchstens 3 HT über der Mitte und steigt am Ende wieder; 4. Ton fällt mindestens 4 HT ohne Wiederanstieg über 2,5 HT; neutraler Ton ohne eigenen Anstieg, nicht höher als die Silbe davor, höchstens 1,1-mal so lang. Genommen wird die erste Fassung, die alle Regeln erfüllt **und** von SenseVoice sicher gehört wird. Bei Silben, die die Erkennung schon in der alten Fassung nicht hört (seltene Silben ohne gängiges Zeichen), entscheidet die Messung allein (`q` = `nur_tonmass`).
- **Ausweichstimmen:** Frauenwörter, die bisher eine Männerstimme sprach (zm_009), bekommen zf_001 oder, wenn das nicht gelingt, eine Frauen-Ausweichstimme (zf_007, zf_092). Männerwörter, die bisher eine andere Männerstimme sprach, bekommen zm_013, wo es gelingt.
- **Stille am Ende** (`mp3trim.py`): Alle übrigen Dateien werden verlustfrei gekürzt, indem ganze MP3-Rahmen am Ende wegfallen (nichts wird neu kodiert; geprüft wird, dass die Dekodierung bis auf den letzten Rahmen gleich bleibt). Danach bleiben etwa 100 ms Stille hinter dem hörbaren Ende (−45 dB unter der Spitze). Neue Fassungen: hörbares Ende + 60 ms, dann wie bisher ausblenden und 100 ms Stille.
- **Lautstärke:** Der Faktor wird wie in `tidy` auf dem ungekürzten Schnitt berechnet und dann fest angewendet, damit Kürzen und eingefügte Pausen die Lautheit nicht verändern.
- **Wortzeiten `t`:** MP3 ohne LAME-Kopf beginnt beim Dekodieren 1.105 Samples (46 ms) später. `t` gilt jetzt in Abspielzeit: alte Werte +46 ms, das letzte Ende höchstens 30 ms nach dem hörbaren Ende.
- Wird ein Satz oder Wort in der neuen Fassung schlechter erkannt als in der alten, bleibt die alte (nur gekürzt).
- Übernahme in die Indizes: `build_befund.py` (neue Dateien mit Hash-Namen, `d` und `t` neu, `veraltet.json`).
- **Ergebnis (Stand 2026-12-06.5 / Männer 2026-12-06.3):** Sätze 1.483 von 1.501 neu (18 behalten, weil die neue Fassung schlechter erkannt wurde); Brummen in 507 Wörtern und Silben geschnitten (Dateien mit mindestens 10 ms Brummen: 250 → 13); Töne bei 287 von 625 gemeldeten Wörtern und Silben neu; 196 behalten (keine Fassung erfüllte Regeln und Erkennung zugleich), 142 zurückgestellt (Folgesilbe, siehe oben) und 人 (Frau) bleibt alt, weil die neue Fassung im Hörtest am r rauschte. Frauenindex: zm_009 von 5 auf 3 Wörter (无, 季度, 咬: keine Frauenfassung wurde sicher erkannt), zf_092/zf_007 von 37 auf 24. Männerindex: andere Männerstimmen von 106 auf 76, neu 散, 傻, 弯, 夺. Alle anderen Dateien nur am Ende gekürzt (zusammen 130 Minuten Stille).

## Neue Sätze in einem Durchgang (`pipeline/befund/neue_saetze.py`, seit 10.12.2026)

Für neue Inhalte (zuerst HSK 2) entsteht jede Satzdatei gleich im Stand nach dem Prüfbericht, ohne den Umweg über `build_sentences.py` und `job_sent.py`:

- Fassungen der Reihe nach: bei zf_001 und Satzanfang im 3. Ton zuerst Anlauf „我说，“; dann Komma als Anlauf und ohne Anlauf je Tempo (0,85/0,8/0,9/0,95, Hörtexte der Prüfung ruhiger mit 0,8 zuerst: `--tempi 0.8,0.85,0.9,0.95`); zuletzt Vorsatz „他说，“ mit bis zu drei Würfen.
- Jede Fassung wie `job_sent.process_raw` (Brummen bei zf_001, Pausen an Satzzeichen, Stille am Ende) und vorn höchstens 50 ms Stille vor dem ersten Laut (ohne Anlauf ließ Kokoro sonst etwa 300 ms stehen).
- Prüfung wie `build_sentences.judge`; gleich klingende Schreibungen (的/得/地, 他/她) gelten als genau gehört. Was danach nicht stimmt: `--gruendlich --ids …` in einen eigenen Ordner (Komma und vier Vorsätze je Tempo, bis zu vier Würfe).
- Übernahme: `build_index.py --out <ordner>` (Hauptindex; Männerrollen und Männerzeilen der Prüfung mit `v`) und `build_index_m.py --saetze <ordner>` (Lernsätze und Textfragen `…-q1…` der Männerstimme; Gesprächs- und Podcastzeilen bleiben bei ihren Rollen).
- `build_index.py` behält seither eigene Silbenaufnahmen und gewählte Quellwörter der Silbentabelle (vorher hätte ein Neubau neun davon auf andere Einsilber umgestellt).

**HSK 2 (Index 2026-12-10.1):** 1.168 Lernsätze und 96 Textfragen in beiden Stimmen, 170 Gesprächs- und Podcastzeilen nach Rolle, 138 Hörtexte des Abschlusstests (Frau/Mann nach `voice` der Aufgabe), zusammen 1.572 Dateien im Hauptindex und 1.261 in `index-m.json`. Geschichten bleiben ohne Ton. 1.476 von 1.572 wurden genau gehört, die übrigen gleich klingend (meist der Name 欣怡 als 心怡/心仪 und 得 als 的). Drei Lernsätze der Männerstimme fehlen absichtlich, dort spricht die Frauenstimme: h2-l09-s18 (星期 wurde in allen Fassungen als 兴起 gehört), h2-l16-s20 (浩然 als 浩冉), h2-l20-s10 (教 jiāo fällt um 3,4 Halbtöne und wird als 叫 gehört).

**HSK 3 (Index 2026-12-14.1):** 2.125 Lernsätze (mit Abwandlungen) und 288 Textfragen in beiden Stimmen, 391 Gesprächs- und Podcastzeilen nach Rolle, 96 Hörtexte des Abschlusstests (Tempo 0,8 zuerst), zusammen 2.900 Dateien im Hauptindex und 2.411 in `index-m.json`; dazu die Zusatzwörter 瓶 青岛 中秋节 春节 in beiden Stimmen. `neue_saetze.py` setzt seither gleich klingende Schreibungen des Namens 欣怡 (心仪, 心怡 …) gleich; vorher probierte jeder Satz mit dem Namen alle rund 20 Fassungen durch. Nicht genau Gehörtes lief mit `--gruendlich` noch einmal (10 besser). Zwei Lernsätze der Männerstimme fehlen absichtlich, dort spricht die Frauenstimme: h3-l35-s14 (月饼 als 阅兵) und h3-l44-s14 (越来越好 endet als 豪). In der Frauenstimme bleibt h3-l24-s04 (丽娜很喜欢海。, 海 am Satzende als 还 gehört) ohne bessere Fassung.

## Hauptstimmen Frau G und Mann B (Qwen3-TTS, seit 15.12.2026, `pipeline/qwen3/`)

Kokoro klang im Hörvergleich deutlich künstlicher als neuere Modelle. In zwei Blindtests setzten sich zwei Stimmen aus Qwen3-TTS 1.7B durch: je eine Vorlage (`vorlagen/frau-g.wav`, `vorlagen/mann-b.wav`), die das Base-Modell ohne Anweisung klont. Eine Lehrer-Anweisung im CustomVoice-Modell dehnte die Wörter und klang müde, darum keine Anweisung.

1. **Auftrag** (`sammeln.py` → `auftrag.json`): alle Wörter und Sätze, die eine Aufnahme haben, in beiden Stimmen; Gesprächs- und Podcastzeilen in der Stimme ihrer Rolle (Männerrollen Mann B). 66 Mehrfachlesungen, deren Lesung Qwen ohne Pinyin-Eingabe nicht sicher trifft, bleiben Kokoro (`bleibt_alt.json`).
2. **Erzeugen** (`produktion.py`, fp32 auf CPU, fortsetzbar über `ergebnis.jsonl`): Wörter als „<Zeichen>。“, Sätze als `zh`. Jede Aufnahme wird mit SenseVoice gegengehört, Einsilber zusätzlich mit einer Tonform-Messung (Praat-Tonhöhe in Halbtönen zum Median der Stimme); bis zu 4 Versuche.
3. **Nachbessern:** Was nicht bestand, bekam bis zu 8 weitere Versuche. Liest Qwen ein Einzelzeichen mit der falschen Lesung (曾 zēng, 吐 tù, 炸 zhá, 种 zhòng), spricht es ein gleich klingendes Zeichen (层, 土, 诈, 肿). Bei sehr kurzen Einsilbern mit 1. Ton hilft ein festes Wortpaar, das nach dem ersten Zeichen geschnitten wird (阴天 → 阴, 藏起来 → 藏, 料理 → 料). Sätze mit 地 als Partikel werden mit 的 gesprochen (gleiche Aussprache de), 还 huán mit eigener Auswahl. Viele Meldungen der Spracherkennung waren nur Gleichklang (Einsilber als Buchstaben, 欣怡/心仪, fehlendes 儿); Lesungen mehrdeutiger Zeichen in Sätzen wurden mit einem Lautmodell (wav2vec2-xlsr-53-espeak, CTC-Abstand zwischen beiden Lesungen) gegengeprüft. Was danach im Hörvergleich nicht überzeugte, bleibt Kokoro (Mann: 扔).
4. **Einbauen** (`einbau.py`): Zuschnitt, Lautstärke, MP3, Gegenhören der gespeicherten Bytes, Wortzeiten, Indizes. Qwen setzt oft leises Summen vor das Wort (Mann B bis 1 s) oder einen Atemzug ans Ende. Der Zuschnitt behält darum vor dem Kern (höchstens 32 dB unter dem Lautesten) nur Reibe- und Hauchlaute (Schwerpunkt ≥ 1,8 kHz) und 40 ms Einschwingen, dahinter höchstens 120 ms Ausklang; ein kurzer stimmloser Rest nach mindestens 50 ms Pause gilt als Atem. Ist dieser Rest ein nur gehauchtes 了, 的 oder 吧 am Satzende, fehlt es danach in der Erkennung, und der Satz wird neu gesprochen. Lautstärke, MP3 und Stille wie bei Kokoro. Wortzeiten `t` kommen aus den Zeichenzeiten von SenseVoice (Wortgruppen durch `/` und Satzzeichen getrennt). Dateien behalten Ordner und Namensstamm, ersetzte Dateien gehen nach `veraltet.json`. Neu in `index-m.json`: die Männerwörter, die bisher fehlten. Silbentabelle: Verweise auf Einsilber zeigen auf die neue Datei. Stimmprobe mit `--probe`. Weitere Wörter: Jede `ergebnis.jsonl` unter `--prod` zählt; Schlüssel, die nicht im Auftrag stehen, werden als Wort eingebaut. Silbentabelle: Gibt es einen neuen Einsilber mit genau der Silbe, verweist die Silbe darauf (`w`), sonst eigene Aufnahme aus `--silben`.

5. **Mehrfachlesungen und Wackler (16.12.2026):** Die 66 Wörter aus `bleibt_alt.json` entstanden nachträglich (Skripte `ersatz.py`, `auswahl.py` bei den Arbeitsdateien): gleich klingendes Zeichen (众 für 中 zhòng, 岛 für 倒 dǎo, 到是 für 倒是) oder Ausschnitt aus einem festen Wortpaar an der Zeitmarke der Spracherkennung (切菜 → 切 qiē, 着急 → 着 zháo, 得走了 → 得 děi). Geprüft mit Erkennung und Tonform; bei Mehrsilbern wird die strittige Silbe einzeln gemessen, bei 不得了 und 谁 zusätzlich das Lautmodell. 得 děi gelang in Mann B nicht und fehlt dort (`weglassen` in der Nachbesserungsliste). 哎 und 扔 (Mann B) nach Hörprobe neu: 哎 als 埃 gesprochen (weniger gehaucht), 扔 einzeln gesprochen, die einzige von 60 Fassungen mit ebenem Ton. Ausschnitte aus fließender Rede klangen zu kurz und abgehackt.

6. **Verschluckte Zischlaute (16.12.2026):** Mann B spricht x, sh, ch usw. im Mittel so deutlich wie Frau G, verschluckt sie aber in einzelnen Sätzen (10 % gegen 2 % bei Frau G; Wörter kaum). Gemessen mit `anlaut_mass.py`: Das Lautmodell (wav2vec2-xlsr-53-espeak) richtet jede Silbe aus, gezählt wird die Dauer des stimmlosen Rauschens (2,5–8 kHz über 60–400 Hz) an der Stelle des Anlauts. Der CTC-Abstand ohne den Anlaut trennt die Stimmen nicht, die Rauschdauer schon. Als verschluckt gilt x und s unter 50 ms, q und c unter 40, ch unter 35, sh unter 30 (sh in leichten Silben wie 晚上 nicht, die sind auch im echten Chinesisch kurz). `nachbau_anlaut.py` spricht die Sätze dreimal neu, `ersetze.py` baut die gewählten Fassungen gezielt in die Indizes ein (Wahl: Zugewinn ≥ 15 ms und alle Zielanlaute über der Grenze, oder ≥ 25 ms; keine neue Schwachstelle). Der Zuschnitt war nicht die Ursache: Er schneidet nur an den Rändern und dort kaum Reibelaut weg. Ergebnis: 244 von 331 markierten Aufnahmen ersetzt (Index 2026-12-16.2 und .3), der Rest bekam in drei Versuchen kein deutlicheres Ergebnis. 检查 (Mann B) bleibt, weil seine Datei in den Tonpaaren steht.

7. **Silbentabelle (16.12.2026):** Silben ohne eigenes Einzelwort spricht die Stimme als Zeichen gleicher Lesung (Kandidaten aus dem Wörterbuch, deren Hauptlesung genau die Silbe ist; bis zu sechs Versuche über die drei häufigsten Zeichen). Eine Fassung zählt nur mit passender Tonform; dazu muss SenseVoice ein Zeichen derselben Lesung hören (`q` = `ton`, wenn auch der Ton stimmt, sonst `silbe`) oder die Silbe in Buchstaben schreiben (`silbe`). Ergebnis: 835 von 1.073 Silben (Frau 433, Mann 402), eingebaut über `einbau.py --silben`. Der Rest bleibt Kokoro mit `v`.

8. **1. Ton der Silbentabelle (16.12.2026):** Die Tabelle spielt je Silbe nur den 1. Ton. Fehlte er in der neuen Stimme, kam er zuerst über ein seltenes Zeichen gleicher Lesung mit Qwen (bis sechs Zeichen; weil die Spracherkennung seltene Zeichen kaum kennt, zählt neben ihr auch das Lautmodell wav2vec2-xlsr-53-espeak: Die Zielsilbe muss vor allen 410 Tabellensilben liegen). Für Silben ohne Zeichen im 1. Ton (lī, mēi, nā …) spricht CosyVoice 3 (Fun-CosyVoice3-0.5B, Apache 2.0) die Silbe aus Pinyin (`[m][ā]`), als Stimmvorlage sechs Einzelwörter der App in derselben Stimme (mit der Erzählvorlage klang CosyVoice behaucht). Prüfung wie oben: Tonform eben, dazu Erkennung oder Lautmodell. Eingebaut mit `silben_ton1.py`, das nur `syllables` im 1. Ton ersetzt, wo die Hauptstimme fehlte. Ergebnis: Frau G 365, Mann B 336 von 410 Silben im 1. Ton neu. Für er, lü, nü, lüe, nüe hat CosyVoice kein Pinyin-Zeichen im 1. Ton.
9. **Letzte Silben im 1. Ton (17.12.2026):** Die 25 Silben, die noch die ältere Kokoro-Stimme spielten (Frau G 11, Mann B 14: chuā, dēn, kēi, tēi, nūn, ruā …), und 94 weitere, die einen anderen Ton der neuen Stimme spielten (46 davon gelungen), bekamen einen neuen Anlauf mit CosyVoice 3 auf zwei Wegen: mehr Versuche aus Pinyin (auch mit der Erzählvorlage und mit seltenen Zeichen wie 忒, 诶, 鞥) und Sprachumwandlung (`inference_vc`): eine schon gespielte Aufnahme derselben Silbe im 1. Ton (zuerst die der anderen neuen Stimme, sonst die Kokoro-Aufnahme) wird in die Zielstimme übertragen; Laute und Tonverlauf kommen aus der Quelle. So entstehen auch er, lü und nü im 1. Ton. Weil beide Prüfer sehr seltene Silben zu häufigen Nachbarn ziehen und das Lautmodell die Behauchung von p, t, k nicht hört, gelten für die Kokoro-Silben zusätzliche Stufen (Index `q` = `nur_tonmass`, wie bei den übrigen nur nach Tonmaß gewählten Silben): Anlaut und Auslaut je von einem Prüfer bestätigt; bei p, t, k Stimmeinsatz 55–200 ms nach dem ersten Laut (b, d, g liegen unter 35 ms) plus Anlaut aus der Erkennung; zuletzt eine Umwandlung, die das Lautmodell mindestens so gut als Zielsilbe hört wie ihre Quelle. Für die Silben mit anderem Ton zählt nur die volle Prüfung. Nach MP3 und Zuschnitt wurde erneut geprüft (ei Mann B und lü Frau G fielen dabei durch und wurden ersetzt bzw. weggelassen). Ergebnis: keine Kokoro-Silbe mehr in der Tabelle; 1. Ton in neuer Stimme Frau G 392, Mann B 381 von 410. ēng (Frau G) besteht keine Prüfung (wie schon die Kokoro-Fassung) und steht als unsicher drin.
10. **Neue Inhalte nachliefern (`nachtrag.py`, seit 17.12.2026):** `sammeln.py` nahm nur, was schon eine Aufnahme hatte. Was auf main stand, aber noch auf den gesammelten Tonlauf wartete, fiel bei der Umstellung durch: die zweiten Hörzeilen des HSK-3-Abschlusstests, die Wiederholungslektionen h3-l25a/h3-l50a, die Fragen der Alltagstexte und zwei verlängerte Podcastzeilen (die App setzte sie aus Wörtern zusammen, Männerzeilen in der Frauenstimme). `nachtrag.py` geht darum von den Inhalten der App aus: `pruefe` listet, was fehlt oder ein anderes `p` hat, `auftrag` schreibt die Liste für `produktion.py`, `einbau` trägt die Aufnahmen ein (Aufbereitung wie `einbau.py`, neue Dateien unter `hskN/s` bzw. `hskN/sm`). Mehrfachlesungen (`lesung_pruefen`) und unsicher Erkanntes übernimmt es nur nach Prüfung mit `--auch`. Vor dem Abschluss einer Stufe `nachtrag.py pruefe` laufen lassen.
11. **Keine Kokoro-Silben mehr (17.12.2026, Index 2026-12-17.3):** Die Silben anderer Töne, die keine bestandene Fassung in den neuen Stimmen hatten (Frau G 413, Mann B 432, meist seltene Silben mit Ton 2–4), spielten noch Kokoro (`v` = `zf_001`/`zm_013`). Die Etappen unter „Pinyin üben“ spielen Silben mit Ton direkt, dort klangen dann zwei Stimmen nacheinander. Diese Einträge sind aus `syllables` entfernt (Dateien in `veraltet.json`), ebenso die Kokoro-Stimmen aus `voices`. Jede der 410 Silben hat weiter mindestens einen Ton in der neuen Stimme; die App nimmt fehlende Silben aus ihren Übungen. Wer später eine dieser Silben neu baut, trägt sie wie unter 9. ein; `einbau.py` darf die entfernten Einträge nicht aus einem älteren Index zurückholen.

12. **Nasal am Wortende (-n, -ng, 20.12.2026):** Qwen lässt den Nasal am Ende einer Äußerung oft ganz weg (医院 klang wie „yīyuè“), Mann B in gut einem Drittel seiner Wörter auf -n/-ng (vor allem im 4. und 3. Ton), Frau G in 2 %. Die Spracherkennung hört das Wort trotzdem, weil sie es aus dem Zusammenhang errät; der Zuschnitt ist nicht die Ursache (schon die Rohaufnahme hat keinen Nasal). Gemessen mit `auslaut_mass.py`: Das Lautmodell (wav2vec2-xlsr-53-espeak) vergleicht den CTC-Verlust mit und ohne Nasal am Ende (`d`) und liefert die höchste Nasal-Wahrscheinlichkeit nach dem letzten Vokal (`p`); fehlend heißt `p` < 0,5 und `d` < 1. Bei -ong schreibt das Modell den Reim meist als ein Zeichen (`onɡ5`), dort zählt, ob es am Ende onɡ/ŋ hört; ob -ing nach -in klingt (`dx` < 0), wird nur vermerkt. Akustisch gegengeprüft (Dauer des nasalen Abschnitts mit viel Energie unter 450 Hz: betroffene Mann-B-Wörter im Median 10 ms, übrige 110 ms). Neue Versuche, anderes Satzzeichen, Komma oder eine Vorlage aus Wörtern mit deutlichem Nasal halfen bei Mann B nicht (0 von 24). `nachbau_auslaut.py` spricht das Wort darum mit einer Folgesilbe, deren Anlaut an derselben Stelle gebildet wird (nach -n 他, nach -ng 个), und schneidet im stillen Verschluss davor; die Länge entspricht den bisherigen Aufnahmen. Frau G versucht es zuerst zweimal ohne Folgesilbe. Bestanden heißt: Erkennung mit Ton, Tonform bei Einsilbern, `p` ≥ 0,8 und `d` ≥ 1,5. Eingebaut mit `ersetze.py` (jetzt für beide Stimmen, Feld `stimme`). **Bei jeder neuen Vertonung** vor dem Einbau alle Wörter und Sätze, deren letzte Silbe auf -n/-ng endet, mit `auslaut_mass.py` messen. Ergebnis (Index 2026-12-20.1): Wörter 751 von 770 ersetzt (Mann B 708, Frau G 43), Sätze HSK 1–3 602 von 617; nach dem Einbau neu gemessen haben 747 der Wörter und 600 der Sätze einen hörbaren Nasal (die übrigen meist -ong, wo die Messung unsicher ist). Nicht ersetzt: 17 Mann-B-Wörter (überwiegend -ong wie 运动, 互动, 加重) und 13 Sätze ohne bestandene Fassung, dazu 万 und 样 (Mann B, nach der MP3 als englisch „one“/„young“ erkannt) und zwei Sätze, die nach dem Einbau nur teilweise erkannt wurden.

**Achtung:** `einbau.py` baut die Indizes aus den Produktionsordnern neu. Ersetzungen mit `ersetze.py` stehen dort nicht und gingen bei einem vollen Lauf verloren. Nach `ersetze.py` darum nur die betroffenen Abschnitte übernehmen (am 16.12. bei der Silbentabelle: nur `syllables` und die neuen `pinyin*/`-Einträge in `veraltet.json`).

Aufruf: `python einbau.py --prod <ordner mit den Teilläufen> --repo <momozi-audio> --probe <ordner mit frau-g.wav, mann-b.wav>`. Danach in der App `scripts/speech/tone-pairs.ts --audio <momozi-audio> --write` (Tonpaare).
