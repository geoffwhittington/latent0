# Adaptive Residency Planner — 1 to 100,000 Worker Scale Simulation

Deterministic simulation comparing **Reactive Loading**, **Static Replication**, and the **Adaptive Self-Learning Residency Planner** (EWMA + Holt trend + hourly/daily/weekly seasonality + path-complete optimization + reliability preference + churn spare buffer + hysteresis/adaptive eviction) across heterogeneous hardware, Zipfian demand, diurnal waves, flash-crowd bursts, worker churn, and strict cryptographic operator independence.

| Workers | Strategy | Warm Req % | Cold-Start Mean (ms) | Cold-Start p95 (ms) | Fleet RAM Util % | Total BW (GB) | Wasted Speculative BW (GB / %) | Completion % | Planner Tick (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Reactive Loading | 93.9% | 990.3 | 3172.6 | 45.76% | 36.50 | 0.00 (0.0%) | 100.0% | 0.00 |
| 1 | Static Replication | 93.9% | 995.3 | 3172.6 | 45.76% | 48.66 | 12.17 (25.0%) | 100.0% | 0.00 |
| 1 | Adaptive Planner | 95.5% | 932.8 | 0.0 | 45.96% | 36.50 | 0.00 (0.0%) | 100.0% | 0.01 |
| 10 | Reactive Loading | 95.4% | 2745.9 | 0.0 | 11.85% | 140.99 | 0.00 (0.0%) | 100.0% | 0.00 |
| 10 | Static Replication | 96.3% | 2089.1 | 0.0 | 12.06% | 150.84 | 0.00 (0.0%) | 100.0% | 0.00 |
| 10 | Adaptive Planner | 98.6% | 1227.6 | 0.0 | 11.92% | 117.20 | 7.52 (6.4%) | 100.0% | 0.02 |
| 100 | Reactive Loading | 93.1% | 2681.3 | 0.0 | 26.59% | 2164.05 | 0.00 (0.0%) | 100.0% | 0.00 |
| 100 | Static Replication | 92.5% | 1454.0 | 0.0 | 37.56% | 2787.51 | 924.46 (33.2%) | 100.0% | 0.00 |
| 100 | Adaptive Planner | 96.8% | 737.0 | 0.0 | 38.30% | 2610.72 | 501.44 (19.2%) | 100.0% | 0.24 |
| 1000 | Reactive Loading | 93.3% | 2378.2 | 0.0 | 7.85% | 4629.00 | 0.00 (0.0%) | 100.0% | 0.00 |
| 1000 | Static Replication | 94.8% | 881.1 | 0.0 | 10.85% | 5845.70 | 1100.93 (18.8%) | 100.0% | 0.00 |
| 1000 | Adaptive Planner | 96.7% | 413.6 | 0.0 | 9.38% | 4159.08 | 204.37 (4.9%) | 100.0% | 1.58 |
| 10000 | Reactive Loading | 94.6% | 2203.0 | 0.0 | 0.83% | 4708.10 | 0.00 (0.0%) | 100.0% | 0.00 |
| 10000 | Static Replication | 96.6% | 804.3 | 0.0 | 1.13% | 5742.64 | 1145.31 (19.9%) | 100.0% | 0.00 |
| 10000 | Adaptive Planner | 97.6% | 412.3 | 0.0 | 1.23% | 4926.81 | 909.28 (18.5%) | 100.0% | 3.91 |
| 100000 | Reactive Loading | 94.9% | 2152.5 | 0.0 | 0.08% | 4400.28 | 0.00 (0.0%) | 100.0% | 0.00 |
| 100000 | Static Replication | 96.5% | 708.5 | 0.0 | 0.11% | 5484.58 | 1297.79 (23.7%) | 100.0% | 0.00 |
| 100000 | Adaptive Planner | 97.1% | 478.6 | 0.0 | 0.12% | 5087.33 | 1033.29 (20.3%) | 100.0% | 4.76 |
