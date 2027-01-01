#!/usr/bin/env bash
# Reproduce every number and figure of the report.   Usage: ./run_all.sh [all|C|D|E|F]
# Independent scripts run at the same time; each one writes <part>/results/<script>.log and its figures.
set -uo pipefail
cd "$(dirname "$0")"
[ -f ../venv/bin/activate ] && source ../venv/bin/activate
mkdir -p C_bayesnet/results D_localization/results E_mdp/results F_rl/results
fail=0; pids=(); names=()
bg()  { local log=$1; shift; python "$@" > "$log" 2>&1 & pids+=($!); names+=("$*"); }
join(){ for i in "${!pids[@]}"; do if wait "${pids[$i]}"; then echo "ok      ${names[$i]}"; else echo "FAILED  ${names[$i]}"; fail=1; fi; done; pids=(); names=(); }

part_C(){ for s in c1_dsep c2_inference c3_sampling c4_learning c5_decision; do bg C_bayesnet/results/$s.log C_bayesnet/$s.py; done; join; }
part_D(){ for s in d2_filtering d3_particle d4_viterbi d5_kidnap; do bg D_localization/results/$s.log D_localization/$s.py; done; join; }
part_E(){ bg E_mdp/results/e2_vi_pi.log E_mdp/e2_vi_pi.py; join          # alone: it measures wall-clock time
          for s in e1_tests e3_experiments e4_bound; do bg E_mdp/results/$s.log E_mdp/$s.py; done
          bg E_mdp/results/e3_experiments_B60.log E_mdp/e3_experiments.py --bmax 60; join; }
part_F(){ bg F_rl/results/f1_modelfree.log F_rl/f1_modelfree.py; join
          bg F_rl/results/f2_modelbased.log F_rl/f2_modelbased.py --sweep; join
          bg F_rl/results/f3_compare.log F_rl/f3_compare.py; join; }

case "${1:-all}" in
  C) part_C;; D) part_D;; E) part_E;; F) part_F;;
  all) part_C; part_D; part_E; part_F;;
  *) echo "usage: $0 [all|C|D|E|F]"; exit 2;;
esac
[ $fail = 0 ] && echo "ALL OK - logs and figures are in <part>/results/" || echo "SOME SCRIPTS FAILED - see the logs"
exit $fail
