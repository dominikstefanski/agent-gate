#!/usr/bin/env bash
# Offline demo: the gate passes reference agent v1 and fails the two seeded regressions,
# then measures the graders with planted defects and hand labels.
set -uo pipefail

SCENARIOS=examples/bike_shop/scenarios
OUT=${OUT:-out/demo}
RUN="uv run --quiet agent-gate"

expect_exit() {
  local want=$1 got=$2 what=$3
  if [[ "$got" -ne "$want" ]]; then
    echo "demo: expected exit $want from $what, got $got" >&2
    exit 1
  fi
  echo "[exit $got, as expected]"
}

banner() { printf '\n==== %s ====\n' "$1"; }

banner "validate scenarios"
$RUN validate "$SCENARIOS"
expect_exit 0 $? "validate"

for version in v1 v2 v3; do
  banner "run: reference agent $version (5 trials per scenario)"
  $RUN run "$SCENARIOS" --agent "agent_gate_demo.agent:$version" --trials 5 \
    --judge heuristic --out "$OUT/$version" --quiet
  status=$?
  if [[ "$version" == "v1" ]]; then expect_exit 0 $status "run $version"; else expect_exit 1 $status "run $version"; fi
done

banner "judge-check: planted defects against v1 transcripts, heuristic judge, hand labels"
$RUN judge-check "$SCENARIOS" --agent agent_gate_demo.agent:v1 --judge heuristic \
  --labels examples/bike_shop/labels/labels.yaml --json "$OUT/mutations.json"
expect_exit 0 $? "judge-check"

echo
echo "demo OK. HTML reports: $OUT/v1/report.html, $OUT/v2/report.html, $OUT/v3/report.html"
