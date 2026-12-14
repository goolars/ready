#!/bin/bash
# v5 training data. Teachers: qwen27b on Adaption (two candidates per new-rule card, one per v4 card; the gemma31b and
# qwen397b candidates already written are kept). On-policy: v2 on this machine, for the v4 cards. The reward judge
# scores each card as soon as it has at least two candidates. Every Adaption call waits out the rate limit.
cd "$(dirname "$0")/.."
PY="../../runtime/appenv/bin/python"
rm -f logs/cand.done
( CARDS=ready_plan_cards_v4_train.csv "$PY" -W ignore candidates.py .. v2 >> logs/cand_v2.log 2>&1 ) &
( for pass in 1 2; do
    CARDS=ready_plan_cards_v5_extra.csv "$PY" -W ignore candidates.py .. qwen27b >> logs/cand_qwen27b.log 2>&1
    CARDS=ready_plan_cards_v4_train.csv "$PY" -W ignore candidates.py .. qwen27b >> logs/cand_qwen27b.log 2>&1
  done; touch logs/cand.done ) &
while true; do
  "$PY" -W ignore -u reward_judge.py .. >> logs/judge.log 2>&1
  if [ -f logs/cand.done ]; then "$PY" -W ignore -u reward_judge.py .. >> logs/judge.log 2>&1; break; fi
  sleep 20
done
wc -l candidates/*.jsonl reward/scores.jsonl
