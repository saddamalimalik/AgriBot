# AgriBot - CS-860 Project 2 (Parts C, D, E, F)

The report and signed declaration are supplied separately. The repository includes Map S, the Bayes net and field log, and all three localization runs.

## Setup

Use Python 3.10 or later and Bash. On Windows, use Linux Python inside WSL for Part F. Its multiprocessing code requires the fork start method. Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p C_bayesnet/results D_localization/results E_mdp/results F_rl/results
```

## Run all four parts

```bash
./run_all.sh
```

To run one part, use `./run_all.sh C`, `./run_all.sh D`, `./run_all.sh E` or `./run_all.sh F`. The script writes logs and figures to each part's `results/` folder. For individual commands, complete the setup above first. Run F1 and F2 before F3 to generate its inputs.

## Test each question

| Task | Command | What to look for |
|---|---|---|
| C1 | `python C_bayesnet/c1_dsep.py` | 45 vs 3455 parameters; ends with "all 6 answers agree with the full joint" |
| C2 | `python C_bayesnet/c2_inference.py` | VE equals enumeration (asserted); factor size and time per elimination order |
| C3 | `python C_bayesnet/c3_sampling.py` | error table for 10^2..10^6 samples; `c3_sampling.png` |
| C4 | `python C_bayesnet/c4_learning.py` | KL table, slowest CPT; `c4_learning.png` |
| C5 | `python C_bayesnet/c5_decision.py` | MEU, VPI, evidence settings with VPI > 2 |
| D1 | derivation in `report.pdf` | - |
| D2 | `python D_localization/d2_filtering.py` | `d2_heatmaps.png`, `d2_error_entropy.png` |
| D3 | `python D_localization/d3_particle.py` | TV per N, smallest N; `d3_particle_tv.png` |
| D4 | `python D_localization/d4_viterbi.py` | disagreement example; `d4_paths.png` |
| D5 | `python D_localization/d5_kidnap.py` | recovery times; `d5_kidnap.png`, `d5_recovery_sim.png` |
| E1 | `python E_mdp/e1_tests.py` | 48,640 states; 11 unit tests `OK` |
| E2 | `python E_mdp/e2_vi_pi.py` | VI and PI reach the same policy; iterations and time |
| E3 | `python E_mdp/e3_experiments.py` | stranding table; `e3_policy_maps_gamma.png`, `e3_policy_maps_mud.png` |
| E3 (extra) | `python E_mdp/e3_experiments.py --bmax 60` | `e3_policy_maps_gamma_B60.png`, `e3_policy_maps_mud_B60.png` |
| E4 | `python E_mdp/e4_bound.py` | loss <= bound in every row; `e4_bound.png` |
| F1 | `python F_rl/f1_modelfree.py` | learning curves; `f1_curves.png` |
| F2 | `python F_rl/f2_modelbased.py --sweep` | choice of m; `f2_curves.png` |
| F3 | `python F_rl/f3_compare.py` (after F1 and F2) | comparison with Q*; `f3_compare.png` |

Hidden map: E and F scripts accept `--map path/to/map_H.txt`, e.g. `python E_mdp/e1_tests.py --map path/to/map_H.txt`
(7 of the 11 unit tests name Map S cells and are skipped on other maps). The Part D scripts accept `--map` and `--data` too, but need run logs recorded on that map.

## Layout

`common/orchard.py` map, motion and sensor model; `C_bayesnet/bn.py` Bayes' net toolkit; `D_localization/hmm.py` filter, Viterbi,
particle filter; `E_mdp/mdp.py` sparse MDP, VI, PI, absorbing chain; `F_rl/rl.py` simulator, Q-learning, SARSA, R-max.
