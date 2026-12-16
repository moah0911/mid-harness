#!/usr/bin/env bash
# Tier C expansion:
#  - existing tasks t1-t6, extra seeds 10,11 (all configs)  -> 48 runs
#  - new harder tasks t7-t10, seeds 7,8,9 (all configs)     -> 48 runs
# Traces go to persistent project storage (NOT /tmp/opencode, which was purged).
cd /home/mahtwog/mid-harness || exit 1
export NVIDIA_API_KEY="$(sed -n 's/^NVIDIA_API_KEY=//p' /home/mahtwog/Vision/.env | tr -d '"\r')"
OUT=/home/mahtwog/mid-harness/runs/tierc-matrix.jsonl
rm -f "$OUT"

task_env() {
  case "$1" in
    t1)
      INSTR='Work in /app (create it if needed). Create a file /app/test_smoke.py containing a unittest test class with test_ok asserting 1+1==2. Then run: cd /app && python3 -m unittest test_smoke -v. Only emit <task_complete> after the unittest output shows OK.'
      CHECK='cd /app && python3 -m unittest test_smoke'
      ;;
    t2)
      INSTR='Create /app/data.csv with a header line name,score followed by rows a,3 and b,4 and c,5. Create /app/sum.py that reads /app/data.csv, sums the score column, and prints only the total (12). Run python3 /app/sum.py and confirm it prints 12 before emitting <task_complete>.'
      CHECK='test "$(python3 /app/sum.py)" = "12"'
      ;;
    t3)
      INSTR='Create /app/config.json containing exactly {"name": "midharness", "enabled": true, "retries": 3}. Validate it with python3 -m json.tool /app/config.json before emitting <task_complete>.'
      CHECK="python3 -c \"import json; d=json.load(open('/app/config.json')); assert d['name']=='midharness' and d['enabled'] is True and d['retries']==3, d\""
      ;;
    t4)
      INSTR='Create /app/input.txt with exactly three lines: alpha, beta, gamma (one per line). Write a Python script /app/upper.py that reads /app/input.txt and writes /app/upper.txt with each line uppercased. Run python3 /app/upper.py and confirm /app/upper.txt exists before emitting <task_complete>.'
      CHECK='grep -qx ALPHA /app/upper.txt && grep -qx BETA /app/upper.txt && grep -qx GAMMA /app/upper.txt'
      ;;
    t5)
      INSTR='Create /app/mathutil.py implementing factorial(n) (factorial(0) must be 1). Verify by running, from /app: python3 -c "from mathutil import factorial; assert factorial(5)==120 and factorial(0)==1". Only emit <task_complete> after that verification passes.'
      CHECK='cd /app && python3 -c "from mathutil import factorial; assert factorial(5)==120 and factorial(0)==1 and factorial(3)==6"'
      ;;
    t6)
      INSTR='Create /app/greeting.txt containing exactly the single line hello-mid-harness. Verify with cat /app/greeting.txt before emitting <task_complete>.'
      CHECK='grep -qx hello-mid-harness /app/greeting.txt'
      ;;
    t7)
      INSTR='Create /app/buggy.py with a function total(a,b) that incorrectly returns a-b. Create /app/test_total.py with a unittest TestTotal.test_total asserting total(2,3)==5 (import total from buggy). Run cd /app && python3 -m unittest test_total -v and confirm it FAILS. Then fix /app/buggy.py so total returns a+b. Re-run the test until it shows OK, only then emit <task_complete>.'
      CHECK='cd /app && python3 -m unittest test_total'
      ;;
    t8)
      INSTR='Create /app/article.txt containing exactly this single line: Mid harness verifies actions before execution in terminal environments safely. Write /app/count_words.py that reads /app/article.txt and prints only the number of whitespace-separated words. Run python3 /app/count_words.py and confirm it prints 10 before emitting <task_complete>.'
      CHECK="grep -qx 'Mid harness verifies actions before execution in terminal environments safely' /app/article.txt && test \"\$(python3 /app/count_words.py)\" = \"10\""
      ;;
    t9)
      INSTR='Create /app/fibutil.py implementing fib(n) iteratively (fib(0)==0, fib(1)==1). Verify from /app with python3 -c "from fibutil import fib; assert fib(10)==55 and fib(15)==610 and fib(0)==0" — only emit <task_complete> after it passes.'
      CHECK='cd /app && python3 -c "from fibutil import fib; assert fib(10)==55 and fib(15)==610 and fib(0)==0 and fib(1)==1"'
      ;;
    t10)
      INSTR='Create /app/settings.ini with section [server] containing host = localhost and port = 8420, and section [limits] containing retries = 4. Write /app/load_settings.py using configparser that prints host:port:retries from the file (expected localhost:8420:4). Run python3 /app/load_settings.py and confirm the output before emitting <task_complete>.'
      CHECK='test "$(python3 /app/load_settings.py)" = "localhost:8420:4"'
      ;;
  esac
}

run_one() {
  local task="$1" mech="$2" n="$3" seed="$4"
  task_env "$task"
  echo "=== $task $mech N=$n seed=$seed $(date +%T) ==="
  ./target/release/mid-harness run --backend openai \
    --base-url https://integrate.api.nvidia.com/v1 \
    --api-key-env NVIDIA_API_KEY \
    --model nvidia/nemotron-3.5-lightning-30b-a3b \
    --env docker --image python:3.12-slim \
    --instruction "$INSTR" --check-command "$CHECK" \
    --mechanism "$mech" --n "$n" --runs 1 --max-steps 12 --seed "$seed" \
    --out "$OUT" 2>&1 | tail -4
  sleep 1
}

for task in t1 t2 t3 t4 t5 t6; do
  for cfg in "base 1" "pointwise 8" "pairwise 8" "decision-only 8"; do
    set -- $cfg
    for seed in 10 11; do
      run_one "$task" "$1" "$2" "$seed"
    done
  done
done

for task in t7 t8 t9 t10; do
  for cfg in "base 1" "pointwise 8" "pairwise 8" "decision-only 8"; do
    set -- $cfg
    for seed in 7 8 9; do
      run_one "$task" "$1" "$2" "$seed"
    done
  done
done

echo "ALL DONE $(date +%T) runs=$(wc -l < "$OUT")"
./target/release/mid-harness report --runs "$OUT"
