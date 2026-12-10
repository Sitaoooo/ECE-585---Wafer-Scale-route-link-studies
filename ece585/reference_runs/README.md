# Reference runs

Output files of our runs of the three study suites, as the simulator wrote them. Use them to compare with your own
runs of the same suites.

| Folder | Suite file (in `ece585/regress/suites/`) | Runs |
|---|---|---|
| `quick` | `study_quick.json` | 30 |
| `w100s` | `study_w100s.json` | 6 |
| `tp` | `study_tp.json` | 6 |

Each run folder `<suite>/<run>/` has:

- `token_records.txt`: the time of every token of every request, in ps.
- `stats/`: the five counter files (see Counters in `ece585/README.md`). In the three TP100s runs `transfers.csv`
  is gzipped (134 MB unpacked).
- `sim_config.json`: the simulation config of the run (`sim_default_spec.json` with the suite's `sim_patch`).

Left out: `run.json`, the printed output and `work/events.json` (up to 2.3 GB per run).

## Code version

- `quick` and `tp`: made with earlier builds of our code. The code on `main` gives the same `token_records.txt`
  and counter files, byte for byte. We checked this for all 30 quick runs and for `TP3_kv16k`.
- `w100s`: made with an earlier build that lacks one later fix: a round end that came while the scheduler was
  planning could be missed, and the pipeline then idled one round. These runs were not repeated with the code on
  `main`, so W100s runs of the current code may differ from them.
- The `W2late` runs were made when this workload was named `H4late`. Its workload file is the same as `W2late.json`.

All runs were built with gcc 11.5.0 on Princeton's Della cluster. We have not compared builds made with other
compilers.

## Compare

After a suite run, for example `python3 ece585/regress/run_suite.py ece585/regress/suites/study_quick.json --out
runs/quick`:

    cmp runs/quick/W1_both/work/token_records.txt ece585/reference_runs/quick/W1_both/token_records.txt
    diff -r runs/quick/W1_both/stats ece585/reference_runs/quick/W1_both/stats
