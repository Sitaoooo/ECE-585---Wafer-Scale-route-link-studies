# ECE 585 scripts

Scripts to build WaferAI-SIM on Princeton's Della cluster, run our study workloads and compare the runs.
Run every command from the top folder of the repository.

## Build

On a login node (compute nodes have no internet). This downloads SystemC, SFML and SQLite into `ece585/deps`
and builds SFML:

    bash ece585/setup/prepare_on_login_node.sh

Then on a compute node. This builds SystemC and the simulator in about 4 minutes:

    srun --ntasks=1 --cpus-per-task=4 --mem=16G --time=00:30:00 bash ece585/setup/build_della.sh

The simulator is `build/npusim`.

## Inputs

The simulator reads four files:

- `--workload-config`: the requests, the model sizes and the program of each pipeline stage. Ours are in
  `ece585/regress/workloads/` (see Workloads below).
- `--hardware-config`: the chip: mesh size, link width, on-chip memory per core and compute array. We use
  `hw_0_A64H60.json`, the chip of the paper's fig12.
- `--simulation-config`: how the network and memory are modeled, the log level, and our `noc` switches. We use
  `sim_default_spec.json`, with each suite's `sim_patch` merged in.
- `--mapping-config`: moves cores. Each line `x:y` puts the program of core x on core y. In `sched_pds` mode,
  x is the core's place in the default layout (prefill on cores 0 to 41, decode on 42 to 62), and no two cores
  may land on the same core. `mapping_default.spec` is empty, so nothing moves.

`run_suite.py` passes all four: the workload named in the suite and these three files, all from
`ece585/regress/workloads/`. A suite entry can name other files with `hardware`, `mapping` and `sim_base`.

## Run

Start an allocation, for example:

    salloc --ntasks=1 --cpus-per-task=8 --mem=16G --time=01:00:00

Then run a suite. Each run gets its own folder under `--out`:

    python3 ece585/regress/run_suite.py ece585/regress/suites/study_quick.json --out runs/quick --jobs 8

To try a single run first (W1 with the DMA engine and KV transfer on, about 30 s):

    python3 ece585/regress/run_suite.py ece585/regress/suites/study_quick.json --out runs/example --only '^W1_both$'

| Suite | Workloads | Runs | Time per run |
|---|---|---|---|
| `study_quick.json` | W1, W3, W8, W12s, W2late | 30 | 0.5 to 2.5 min |
| `study_w100s.json` | W100s | 6 | about 21 min |
| `study_tp.json` | TP3, TP100s | 6 | TP3 about 2 min, TP100s about 30 min |

`--only` runs a subset, for example `--only '^W1_'`. In a run folder, `work/token_records.txt` has the time of
every token (in ps) and `stats/` has the counters (see Counters).

The quick and W100s suites run each workload in six configurations: `base` (DMA engine and KV transfer off),
`dma`, `kv` (16 KiB receive buffer), `both`, `kv4m` and `both4m` (4 MiB buffer). The TP suite runs `kvoff`,
`kv16k` and `kv4m`, all with the DMA engine on. All runs use packet mode and
`noc.start_input_only`.

## Counters

`npusim --stats-dir DIR` writes five CSV files into `DIR` when the run ends; the suites pass it, so every run folder
has them in `stats/`. The counters only observe: runs with and without the option are identical. Times are in ns.

- `links.csv`: one row per router, port, network and message kind. Ports `W`, `E`, `N` and `S` are the links to the
  neighboring routers, `CORE` the router's own core and `HOST` the host; `_IN` marks the incoming side. Networks:
  `data` and `ctrl`. Kinds: `CONFIG`, `S_DATA` (START data), `DATA_ACT` (stage activations), `DATA_KV`, `DATA_COLL`
  (transfers inside a tensor-parallel group), and on the control network `REQUEST`, `ACK` and `DONE`. Columns:
  messages, packets, bytes and the time the link was busy.
- `queues.csv`: one row per router queue (`din_` and `dout_` for data in and out, `cin_` and `cout_` for control,
  `host_` for the host's queues). Columns: average, maximum and final occupancy, `msg_ns` (messages times time
  waited), and the time the front message could not move, by cause: `next_full_ns` (the next router's input was
  full), `core_busy_ns` (the receiving core was busy or its KV buffer full), `locked_ns` (the output was locked by
  another packet train) and `out_full_ns` (the output queue was full).
- `cores.csv`: one row per core: time waiting for the receiver's "ready" (`ack_wait_ns`), for data
  (`recv_data_ns`) and for START data (`recv_start_ns`), sending data itself (`send_data_ns`), DMA engine busy
  (`dma_busy_ns`), KV writes into HBM (`kv_hbm_write_ns`) and KV writes waiting for the core's own HBM reads
  (`kv_hbm_wait_ns`). `kv_hbm_charged_ns` is always 0.
- `transfers.csv`: one row per transfer: kind (`activation`, `kv` or `collective`), source and destination core,
  tag, request (KV), packets, bytes, and the times of the REQUEST, the "ready", the first and last packet sent, the
  last packet received and, for KV, the last byte in HBM.
- `requests.csv`: one row per request: its decode pipeline, the start of its prefill and its admission to decode.

With the environment variable `WAFERAI_TRACE_DIR` set to a folder, `--stats-dir` also writes a trace there. It
shows which transfer waited behind which, for example whether a KV transfer held up an all-reduce step. It only
observes, too.

- `waits.csv`: one row per router queue, cause, waiting packet and blocker: the waiting packet's type, source,
  destination, tag and transfer id (`row`, its `id` in `transfers.csv`), what it waited behind (`b_` columns: the
  packet at the front of the full queue, or for `locked` the tag of the transfer holding the lock), and the summed
  wait with its first and last time.
- `prims.csv`: every send and receive step of every core: core, `S` or `R`, step type, tag, the peer core (sends)
  or the number of messages expected (receives), start and end.
- `barriers.csv`: the time of every round end (`P` prefill, `D` decode).

## Compare

    module load anaconda3/2025.12
    python3 ece585/analysis/compare_configs.py --suite-dir runs/quick --workload all --out analysis/quick

This writes tables, figures and a `summary.md` for each workload into `analysis/quick/<workload>`. It needs
numpy, pandas and matplotlib 3.7 or newer.

`python3 ece585/regress/compare_runs.py RUN_A RUN_B` compares two run folders: token times, printed output,
core logs and event trace.

`ece585/reference_runs/` has the token times and counter files of our runs of the three suites, to compare with
yours (see its README).

## Workloads

All use the model of the paper's fig12 workload S42_21. W workloads run 6 prefill and 3 decode pipelines of 7 stages
(cores 0 to 41 and 42 to 62). TP workloads run 4 cores per stage (cores 0 to 27 prefill, 28 to 55 decode).

- W1: 4 requests at once, 2 decode steps each.
- W3: 3 waves of 4 requests, at the start, at 30 ms and at 60 ms, 2 decode steps each.
- W8: 8 requests at once, 4 decode steps each.
- W12s: 12 requests, one every 5 ms, 4 decode steps each.
- W2late: 2 requests; the second arrives at 300 ms, after the decode cores went idle.
- W100s: the 100 requests of S42_21 at once, 64 decode steps each. W100 is the same with 378
  decode steps (an estimated 2 hours per run).
- TP1, TP3 and TPgap: the requests of W1, W3 and W2late on 4 cores per stage. TP100s: 100 requests,
  36 decode steps each.

`python3 ece585/regress/make_workloads.py` writes these files, and with `--check` it tells whether they are up to date.

## Notes

- `noc.dma_engine`, `noc.kv_transfer` and `noc.start_input_only` are on by default in `sched_pds` mode. Set
  all three to false to get the original behavior (with our bug fixes).
- `noc.use_beha_noc` is true in the default simulation config: each transfer then crosses the mesh as one
  message, and router queues are not simulated. Every suite sets it to false (packet mode), as our study
  needs. To try other settings, copy a suite file and edit its `sim_patch`, which is merged into the
  simulation config.
- The KV transfer needs the fixed-rate HBM model (`memory.use_beha_dram` true, the default). To time memory
  with DRAMSys instead, set `noc.kv_transfer` to false.
- The paper's fig11 workloads (300 requests) also need `noc.kv_transfer` set to false.
