# Nachbesserung nach dem Audio-Prüfbericht (06.12.2026)

Verfahren und Gründe: `VERFAHREN.md`, Abschnitt „Nachbesserung nach dem Audio-Prüfbericht“. Die Skripte lesen die Datenbank im Zustand vor der Nachbesserung (`AUDIO_BASE`, Standard: dieses Repo) und schreiben in eigene Ausgabeordner; erst `build_befund.py` ändert das Repo.

1. Listen: `BEFUND_CSV=<Befundliste.csv> python screen_woerter.py`, dann `lists_sent.py` und `lists_words.py` → `todo_sent.tsv`, `todo_ton.tsv`, `todo_hum.tsv`.
2. Sätze: `python job_sent.py --liste todo_sent.tsv --out out_sent --shard i/n` (`MOMOZI_V2` = Pfad zum App-Repo, für die Satztexte).
3. Töne und Ausweichstimmen: `python job_ton.py --liste todo_ton.tsv --out out_ton --shard i/n`.
4. Brummen in Wörtern/Silben: `python job_hum.py --liste todo_hum.tsv --out out_hum --shard i/n`.
5. Übernahme: `python build_befund.py --repo <momozi-audio> --sent out_sent --hum out_hum --ton out_ton --version … --version-m …`.
6. Hörprobe alt → neu: `python hoerprobe.py ziel.mp3 alt1.mp3 neu1.mp3 …`.
7. Nachträge nach der Hörprobe: Folgesilben-Wörter `job_tail.py` (mit `tail2.py`), r-Wörter `python r_lauf.py --out out_r --shard i/n 'WORT|pinyin' …`. Gewählte Fassungen als `ton.*.jsonl` (Felder `v`, `art`, `k`, `neu`, `d`, `stimme`, `fassung`) mit `build_befund.py --ton <ordner> --nur-neu` übernehmen.

Danach in momozi-v2 `scripts/speech/tone-pairs.ts --audio <momozi-audio> --write` laufen lassen (Tonpaare hängen an den Dateinamen).
