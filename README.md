# PDC Assignment 4: MPI Communication, Collectives and Performance

## Description

MPI programs in C for point-to-point communication (Q1) and collective operations (Q2), plus a performance analyzer (Q3) in Python that times serial and parallel code, computes metrics and generates plots.

**Chosen workload:** Option 3, Monte-Carlo estimation of pi, for n = 10^6, 10^7, 10^8 and p = 1, 2, 4, 8, with five runs each (median used).

The serial version is single-process vectorised NumPy code (this is T_S). The parallel version uses Python `multiprocessing.Pool`, where each worker samples n/p points with an independent random seed and the parent sums the counts. Timings include task dispatch and result collection, not pool start-up.

## Machine specs

| Item | Value |
|---|---|
| CPU model | Intel Core i5-8365U @ 1.60 GHz |
| Cores / threads | 4 cores / 8 logical processors |
| RAM | 8 GB |
| OS | Windows 11 |

## Install and run

Q3 (one command):

    pip install -r requirements.txt && python src/main.py

This runs the benchmark, computes the metrics, prints the table and saves all figures. `python src/main.py --quick` runs a fast test with small sizes.

Q1 and Q2 (OpenMPI or MS-MPI):

    mpicc q1/p1a_chain.c -o p1a_chain && mpirun -np 4 ./p1a_chain
    mpicc q1/p1b_ring_blocking.c -o p1b_ring_blocking && mpirun -np 4 ./p1b_ring_blocking
    mpicc q1/p1b_ring_nonblocking.c -o p1b_ring_nonblocking && mpirun -np 6 ./p1b_ring_nonblocking
    mpicc q1/p1c_alltoall.c -o p1c_alltoall && mpirun -np 3 ./p1c_alltoall
    mpicc q2/p2a_sum.c -o p2a_sum && mpirun -np 4 ./p2a_sum
    mpicc q2/p2b_primes.c -o p2b_primes && mpirun -np 4 ./p2b_primes 2 100000
    mpicc q2/p2c_matvec.c -o p2c_matvec && mpirun -np 4 ./p2c_matvec

Output lines from different ranks may appear in any order.

## Question 1 and 2 output

- Q1a (p = 4): chain gives 42 -> 84 -> 94.
- Q1b ring (p = 4 and p = 6): blocking and non-blocking versions give the same result.
- Q1c all-to-all (p = 3): every process received the correct values.
- Q2a array sum (p = 1, 2, 4): 500000500000, correct.
- Q2b primes in [2, 100000]: 9592.
- Q2c matrix-vector (p = 2, 4): matches the serial result.

<paste your own output screenshots here, e.g. ![Q1a](screenshots/q1a.png)>

## Results

Copied from terminal output:

```
     workload         n  p    T_S    T_P  speedup  efficiency    cost  overhead  serial_fraction
montecarlo_pi   1000000  1 0.0276 0.0271   1.0188      1.0188  0.0271   -0.0005              NaN
montecarlo_pi   1000000  2 0.0276 0.0166   1.6653      0.8327  0.0332    0.0056           0.2010
montecarlo_pi   1000000  4 0.0276 0.0185   1.4926      0.3731  0.0741    0.0464           0.5600
montecarlo_pi   1000000  8 0.0276 0.0805   0.3434      0.0429  0.6440    0.6164           3.1852
montecarlo_pi  10000000  1 0.2990 0.2528   1.1829      1.1829  0.2528   -0.0462              NaN
montecarlo_pi  10000000  2 0.2990 0.1953   1.5314      0.7657  0.3905    0.0915           0.3060
montecarlo_pi  10000000  4 0.2990 0.2170   1.3778      0.3444  0.8681    0.5691           0.6344
montecarlo_pi  10000000  8 0.2990 0.1774   1.6851      0.2106  1.4196    1.1206           0.5354
montecarlo_pi 100000000  1 3.6161 2.7792   1.3012      1.3012  2.7792   -0.8370              NaN
montecarlo_pi 100000000  2 3.6161 1.8978   1.9055      0.9527  3.7955    0.1794           0.0496
montecarlo_pi 100000000  4 3.6161 1.5812   2.2870      0.5718  6.3247    2.7085           0.2497
montecarlo_pi 100000000  8 3.6161 1.8007   2.0082      0.2510 14.4056   10.7895           0.4262

Problem size needed for E >= 0.6 (from measured sizes):
  p=1: n >= 1,000,000
  p=2: n >= 1,000,000
  p=4: larger than largest measured n
  p=8: larger than largest measured n
```

## Figures

![Execution time](figures/1_time_vs_p.png)
![Speedup](figures/2_speedup_vs_p.png)
![Efficiency](figures/3_efficiency_vs_p.png)
![Total overhead](figures/4_overhead_vs_p.png)
![Dashboard](figures/5_dashboard.png)

## Analysis

This study measures how a multiprocessing Monte-Carlo estimate of pi performs for three problem sizes and up to eight processes. The samples are independent and workers communicate only by returning one count each, so the problem is embarrassingly parallel. Speedup is S = T_S / T_P, efficiency is E = S / p, cost is C = p x T_P and total overhead is T_o = p x T_P - T_S. The best speedup was 2.29 at n = 100,000,000 and p = 4.

Overhead is the main reason speedup stays below the ideal value. Its sources are task dispatch and inter-process communication, result collection, idle time while waiting for the slowest worker, operating system scheduling, and contention for shared memory bandwidth and cache. At n = 100,000,000 the total overhead grows from 0.18 s at p = 2 to 2.71 s at p = 4 and 10.79 s at p = 8, and the cost grows from 3.80 to 14.41, so the parallel code does far more total work for the same answer. The timings do not separate these sources, so their individual shares are not known. Negative overhead at p = 1 means p x T_P was smaller than T_S, which comes from timing variation between the serial baseline and the pool runs, not from real super-linear speedup.

Efficiency falls as p grows: at n = 100,000,000 it is 0.95 at p = 2, 0.57 at p = 4 and 0.25 at p = 8. Small problems are hit hardest. At n = 1,000,000 the p = 8 run is slower than serial (speedup 0.34) because the work per process is too small to hide the fixed costs. If efficiency improves with n, useful work is growing faster than overhead, which is the idea behind isoefficiency. Only p = 2 reaches E >= 0.6 in the measured sizes, so p = 4 and p = 8 need a larger n to stay efficient.

Scalability is also limited by hardware. The machine has 4 physical cores and 8 logical processors (hyper-threading), so p = 8 only gives two workers per physical core, which share the same execution units and cache. The fastest run for n = 100,000,000 is at p = 4 (1.58 s) and p = 8 is slower (1.80 s), which matches this limit: beyond 4 workers, extra processes add overhead and contention instead of real parallel capacity. This is also a low-power laptop processor, so its clock speed can drop as more cores become busy, which further limits speedup.

The experimentally determined serial fraction is f = (1/S - 1/p) / (1 - 1/p). For n = 100,000,000 it is 0.05, 0.25 and 0.43 for p = 2, 4 and 8. By Amdahl's law the parallel fraction is about 1 - f when f is steady, which would be about 0.95 at p = 2. Because f rises with p instead of staying constant, it points to growing overhead and hardware contention, not to more serial source code. If f = 0.05 were a real serial fraction, the speedup at p = 8 would be about 5.9, but the measured value is 2.0. The speedup curve therefore shows that the program is almost fully parallel, and that its scaling is limited by overhead and hardware.
