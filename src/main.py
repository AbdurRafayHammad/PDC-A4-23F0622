"""Runs everything end-to-end: benchmark -> metrics -> plots.
Workload: Option 3, Monte-Carlo estimation of pi.
Usage: python src/main.py            (full: n=1e6,1e7,1e8; p=1,2,4,8; 5 runs)
       python src/main.py --quick    (tiny sizes, for testing the pipeline)
"""
import csv, os, sys, time
import numpy as np
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw_timings.csv")
BATCH = 2_000_000  # samples per numpy batch (keeps memory small)


def count_inside(args):
    """Count random points inside the unit quarter circle (vectorised NumPy)."""
    n, seed = args
    rng = np.random.default_rng(seed)
    inside, done = 0, 0
    while done < n:
        m = min(BATCH, n - done)
        x = rng.random(m); y = rng.random(m)
        inside += int(np.count_nonzero(x * x + y * y <= 1.0))
        done += m
    return inside


def serial_pi(n, seed=0):
    return 4.0 * count_inside((n, seed)) / n


def parallel_pi(n, p, pool):
    base, extra = divmod(n, p)
    tasks = [(base + (1 if i < extra else 0), 1000 + i) for i in range(p)]  # independent seeds
    return 4.0 * sum(pool.map(count_inside, tasks)) / n


def main():
    quick = "--quick" in sys.argv
    sizes = [10**4, 10**5, 10**6] if quick else [10**6, 10**7, 10**8]
    procs = [1, 2, 4, 8]
    runs = 2 if quick else 5
    os.makedirs(os.path.dirname(RAW), exist_ok=True)
    with open(RAW, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        for n in sizes:
            # p = 0 marks the serial baseline T_S (best single-threaded code, no pool)
            for r in range(1, runs + 1):
                t = time.perf_counter(); serial_pi(n); dt = time.perf_counter() - t
                w.writerow(["montecarlo_pi", n, 0, r, f"{dt:.6f}"])
            for p in procs:
                with Pool(p) as pool:                      # pool startup excluded; task dispatch included
                    for r in range(1, runs + 1):
                        t = time.perf_counter(); parallel_pi(n, p, pool); dt = time.perf_counter() - t
                        w.writerow(["montecarlo_pi", n, p, r, f"{dt:.6f}"])
                f.flush()
            print(f"finished n={n:,}", flush=True)
    import metrics, plot
    metrics.main()
    plot.main()


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
