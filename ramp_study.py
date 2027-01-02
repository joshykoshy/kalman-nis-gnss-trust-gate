"""Slow-ramp detectors compared at the same false-alarm rate. Prints the tables, saves ramp_roc.png.

The filter runs with only its single-fix gate and logs the whitened innovation of every fix. Every slow
detector then reads the same log. Fixes the gate rejects are withheld from all of them, so nothing
the gate caught is credited to a slow detector (a second table leaves those fixes in).
False alarm = one trip of the slow detector in clean flight, after WARM s; trips closer than MERGE s count once."""
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trust_gate import (simulate, run_filter, cusum_step, CHI2_FIX, WIN, W_HI, CUS_K, CUS_H,
                        T_ATTACK, T_ATTACK_END, GNSS_EVERY)

RAMPS = [0.5, 1.0, 2.0]                                # m/s
TUNE, REPORT = range(100, 140), range(200, 280)        # attack seeds: choose settings / report
CLEAN_CAL, CLEAN_REPORT = range(1000, 2500), range(5000, 6500)   # clean seeds: set thresholds / report
CLEAN_LOOPS = [range(5000, 6000), range(1000, 2000)]   # clean seeds for the before/after table: report, calibration
WARM, MERGE = 20, 20                                   # fixes (s)
A, B = int(T_ATTACK), int(T_ATTACK_END)                # used for scoring only, never by a detector
OFFSET = 15.0                                          # ROC: caught before the spoofed fix is this far off (m)


def innovations(job):
    seed, ramp = job
    log = []
    run_filter(simulate(seed, "carryoff" if ramp else None, ramp), slow_test=None, log=log)
    return log


def window(E, _, ok):                                  # sliding NIS sum, warm-up filled with the expected value 2
    nis, hist, out = np.sum(E**2, axis=2), np.full((len(E), WIN), 2.0), np.zeros(E.shape[:2])
    for i in range(E.shape[1]):
        hist = np.where(ok[:, i, None], np.c_[hist[:, 1:], nis[:, i]], hist)
        out[:, i] = hist.sum(axis=1)
    return out


def scalar_cusum(E, k, ok):                            # direction-blind CUSUM on the NIS
    nis, s, out = np.sum(E**2, axis=2), np.zeros(len(E)), np.zeros(E.shape[:2])
    for i in range(E.shape[1]):
        s = np.where(ok[:, i], np.maximum(0, s + nis[:, i] - k), s)
        out[:, i] = s
    return out


def vector_cusum(E, k, ok):                            # the one in run_filter
    c, out = np.zeros((len(E), 2)), np.zeros(E.shape[:2])
    for i in range(E.shape[1]):
        c = np.where(ok[:, i, None], cusum_step(c, E[:, i], k), c)
        out[:, i] = np.linalg.norm(c, axis=1)
    return out


def score(det, k, E, withhold=True):
    return det(E, k, (np.sum(E**2, axis=2) <= CHI2_FIX) | (not withhold))


def trips(stat, h):
    """Number of false trips in clean runs."""
    hits = [np.flatnonzero(row) for row in stat[:, WARM:] > h]
    return sum(1 + int(np.sum(np.diff(i) > MERGE)) for i in hits if len(i))


def hours(seeds):
    return len(seeds) * (300 - WARM) / 3600


def calibrate(stat, target):
    """Lowest threshold with no more than target false trips."""
    lo, hi = np.quantile(stat, 0.9), stat.max()
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if trips(stat, mid) > target else (lo, mid)
    return hi


def latency(stat, h):
    """Seconds from the attack start to the first new crossing; inf = missed until the attack ends."""
    over = stat > h
    new = over[:, A:B] & ~over[:, A - 1:B - 1]
    return np.where(new.any(axis=1), new.argmax(axis=1), np.inf)


def table(E, clean, rows, withhold, seeds):
    print(f"{'detector':22s} {'threshold':>9s} {'false trips':>12s} {'per hour':>9s}" + "".join(f"{f'{r} m/s':>20s}" for r in RAMPS))
    for name, det, k, h in rows:
        n = trips(score(det, k, clean, withhold), h)
        cells = [latency(score(det, k, E[r], withhold), h) for r in RAMPS]
        print(f"{name:22s} {h:9.2f} {n:12d} {n / hours(seeds):9.2f}"
              + "".join(f"{np.median(c):8.1f} s, {np.isinf(c).sum():2d} missed" for c in cells))


def in_loop(job):
    """One closed-loop run: RMS error, error at the end, first alarm, share of fixes rejected."""
    seed, attack, ramp, test, rollback = job
    sim = simulate(seed, attack, ramp)
    est, _, alarm = run_filter(sim, slow_test=test, rollback=rollback)
    err, alarm = np.linalg.norm(est - sim["pos"], axis=1), alarm[::GNSS_EVERY]
    m = (sim["t"] >= T_ATTACK) & (sim["t"] < T_ATTACK_END) if attack else np.ones(len(err), bool)
    hit = np.flatnonzero(alarm[A:])
    return np.sqrt(np.mean(err[m] ** 2)), err[-100:].mean(), hit[0] if len(hit) else np.inf, alarm.mean()


def main():
    with Pool(6) as pool:
        get = lambda seeds, ramp: np.array(pool.map(innovations, [(s, ramp) for s in seeds], 4))
        cal, tune = get(CLEAN_CAL, 0), {r: get(TUNE, r) for r in RAMPS}

        print(f"1. SETTINGS: seeds {TUNE[0]}-{TUNE[-1]}, clean seeds {CLEAN_CAL[0]}-{CLEAN_CAL[-1]} ({hours(CLEAN_CAL):.0f} h)")
        target = trips(score(window, 0, cal), W_HI)
        rows = {"window": ("window NIS (old)", window, 0, W_HI)}
        for name, det, ks in [("scalar", scalar_cusum, [2.5, 3.0, 3.5, 4.0]), ("vector", vector_cusum, [0.4, 0.6, 0.8, 1.0, 1.2])]:
            tried = []
            for k in ks:                               # drift with the lowest mean latency over all speeds, a miss counting as 60 s
                h = calibrate(score(det, k, cal), target)
                cost = np.mean([np.minimum(latency(score(det, k, tune[r]), h), B - A).mean() for r in RAMPS])
                tried.append((cost, k, h))
                print(f"   {name} CUSUM drift {k:.1f}: threshold {h:6.2f}, mean latency {cost:.1f} s")
            _, k, h = min(tried)
            rows[name] = (f"{name} CUSUM k={k:.1f}", det, k, h)
        table(tune, cal, rows.values(), True, CLEAN_CAL)
        _, _, k, h = rows["vector"]
        print(f"   run_filter uses drift {CUS_K}, threshold {CUS_H}; this run found {k}, {h:.2f}")

        rep, clean = {r: get(REPORT, r) for r in RAMPS}, get(CLEAN_REPORT, 0)
        rows["vector"] = (f"vector CUSUM k={CUS_K}", vector_cusum, CUS_K, CUS_H)
        print(f"\n2. REPORT: seeds {REPORT[0]}-{REPORT[-1]}, clean seeds {CLEAN_REPORT[0]}-{CLEAN_REPORT[-1]} ({hours(CLEAN_REPORT):.0f} h). Median latency, runs missed of {len(REPORT)}")
        table(rep, clean, rows.values(), True, CLEAN_REPORT)
        for r in RAMPS:
            shut = np.sum(rep[r][:, B - 10:B] ** 2, axis=2) > CHI2_FIX
            shut = shut.mean(axis=1) > 0.5             # the single-fix gate itself is rejecting most fixes at the end
            miss = [np.isinf(latency(score(d, k, rep[r]), h)) for _, d, k, h in (rows["window"], rows["vector"])]
            print(f"   {r} m/s: missed but shut out by the single-fix gate: window {np.sum(miss[0] & shut)} of {miss[0].sum()}, vector CUSUM {np.sum(miss[1] & shut)} of {miss[1].sum()}")
        print("   Same comparison with the fixes the gate rejected left in (thresholds set again on the calibration seeds):")
        target = trips(score(window, 0, cal, False), W_HI)
        table(rep, clean, [rows["window"]] + [(n, d, k, calibrate(score(d, k, cal, False), target))
              for n, d, k, _ in (rows["scalar"], rows["vector"])], False, CLEAN_REPORT)

        fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for (name, det, k, h), color in zip((rows["window"], rows["vector"]), ("tab:gray", "tab:blue")):
            noise = score(det, k, clean)
            grid = np.r_[h, np.linspace(0.6 * h, 1.5 * h, 60)]
            rate = np.array([trips(noise, g) for g in grid]) / hours(CLEAN_REPORT)
            for a, r in zip(ax, RAMPS):
                s = score(det, k, rep[r])
                caught = np.array([100 * np.mean(latency(s, g) <= OFFSET / r) for g in grid])
                a.plot(rate[1:], caught[1:], c=color, label=name)
                a.plot(rate[0], caught[0], "o", c=color)
                a.set_title(f"{r} m/s ramp: caught within {OFFSET / r:g} s")
        for a in ax:
            a.set_xscale("log"); a.set_xlim(0.1, 20); a.set_ylim(0, 100); a.grid(alpha=.3)
            a.set_xlabel("false trips per hour of clean flight")
        ax[0].set_ylabel(f"runs caught before {OFFSET:g} m offset (%)"); ax[0].legend(frameon=False, loc="upper left")
        fig.tight_layout(); fig.savefig("ramp_roc.png", dpi=110)

        print(f"\n3. WHOLE FILTER, before -> after. Seeds {REPORT[0]}-{REPORT[-1]}; the long clean rows use 1000 seeds each")
        print(f"{'scenario':18s} {'slow test':18s} {'median RMS m':>12s} {'over 10 m at end':>17s} {'median first alarm':>19s} {'fixes rejected':>15s}")
        cases = [("clean", None, 1, REPORT), *[(f"clean {s[0]}-{s[-1]}", None, 1, s) for s in CLEAN_LOOPS]] + [(f"carry-off {r} m/s", "carryoff", r, REPORT) for r in RAMPS]
        for name, attack, ramp, seeds in cases + [("jump", "jump", 1, REPORT), ("jamming", "jamming", 1, REPORT)]:
            for label, test, rollback in [("window", "window", True), ("CUSUM", "cusum", True), ("CUSUM, no rewind", "cusum", False)]:
                if seeds in CLEAN_LOOPS and not rollback:
                    continue
                rms, end, first, rejected = np.array(pool.map(in_loop, [(s, attack, ramp, test, rollback) for s in seeds], 4)).T
                lat = f"{np.median(first):.1f} s" if attack else "-"
                print(f"{name:18s} {label:18s} {np.median(rms):12.1f} {np.sum(end > 10):10d} of {len(end):4d} {lat:>17s} {100 * rejected.mean():14.2f}%")


if __name__ == "__main__":
    main()
