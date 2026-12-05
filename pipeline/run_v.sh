#!/bin/bash
# Neue Lernsätze (Abwandlungen h1-lNN-vNN, momozi-v2 PR #174) in beiden Stimmen, je 2 Shards, fortsetzbar
cd /home/user/tts; export PYTHONPATH=.
for i in 0 1; do
  nice -n 5 .venv/bin/python build_sentences.py --voice zf_001 --out out_v_f$i --shard $i/2 probe/v_neu.json >> out_v_f$i.log 2>&1 &
  nice -n 5 .venv/bin/python build_sentences.py --voice zm_013 --out out_v_m$i --shard $i/2 probe/v_neu.json >> out_v_m$i.log 2>&1 &
done
wait
echo FERTIG
