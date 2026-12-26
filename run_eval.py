"""Evaluate the trust gate. Prints a results table, saves trust_gate_results.png."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trust_gate import simulate, run_filter, dead_reckon, T_ATTACK, T_ATTACK_END, GNSS_EVERY

SEEDS = range(20)


def rms(a, b, m):
    return float(np.sqrt(np.mean(np.sum((a[m] - b[m]) ** 2, axis=1))))


def raw_gnss(sim):  # hold last fix (what an ungated receiver would report)
    g = sim["gnss"].copy()
    for k in range(1, len(g)):
        if np.isnan(g[k, 0]):
            g[k] = g[k - 1]
    return g


def evaluate(attack, seed):
    sim = simulate(seed, attack)
    est, trust, alarm = run_filter(sim)
    t, truth = sim["t"], sim["pos"]
    m = (t >= T_ATTACK) & (t < T_ATTACK_END) if attack else np.ones(len(t), bool)
    fix = np.arange(len(t)) % GNSS_EVERY == 0
    out = dict(gated=rms(est, truth, m), raw=rms(raw_gnss(sim), truth, m), ins=rms(dead_reckon(sim), truth, m))
    if attack:
        hit = np.where(alarm & fix & (t >= T_ATTACK))[0]
        out["lat"] = t[hit[0]] - T_ATTACK if len(hit) else np.nan
    else:
        out["fa"] = alarm[fix].mean()
    return out, sim, est, trust


def main():
    print(f"{'scenario':10s} {'RMS gated':>10s} {'RMS raw':>9s} {'RMS INS':>9s} {'latency s':>10s} {'false alarm':>12s}  (median of {len(SEEDS)} seeds)")
    for attack in [None, "carryoff", "jump", "jamming"]:
        rs = [evaluate(attack, s)[0] for s in SEEDS]
        med = lambda k: np.nanmedian([r[k] for r in rs]) if k in rs[0] else np.nan
        fa = f"{100 * np.mean([r['fa'] for r in rs]):.2f}%" if not attack else "-"
        lat = f"{med('lat'):.1f}" if attack else "-"
        print(f"{attack or 'clean':10s} {med('gated'):10.1f} {med('raw'):9.1f} {med('ins'):9.1f} {lat:>10s} {fa:>12s}")
    fig, ax = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
    for j, attack in enumerate(["carryoff", "jump", "jamming"]):
        _, sim, est, trust = evaluate(attack, 0)
        t, truth = sim["t"], sim["pos"]
        ax[0, j].plot(t, np.linalg.norm(raw_gnss(sim) - truth, axis=1), c="tab:red", lw=.8, label="raw GNSS")
        ax[0, j].plot(t, np.linalg.norm(dead_reckon(sim) - truth, axis=1), c="tab:gray", lw=.8, label="pure INS")
        ax[0, j].plot(t, np.linalg.norm(est - truth, axis=1), c="tab:blue", lw=1.4, label="gated KF")
        ax[0, j].set_title(attack); ax[0, j].set_ylim(0, 150)
        ax[1, j].plot(t, trust, c="tab:green"); ax[1, j].set_xlabel("time (s)")
        for a in ax[:, j]:
            a.axvline(T_ATTACK, c="k", ls=":")
    ax[0, 0].set_ylabel("position error (m)"); ax[1, 0].set_ylabel("trust (0-1)")
    ax[0, 0].legend(frameon=False)
    fig.tight_layout(); fig.savefig("trust_gate_results.png", dpi=110)
    print("saved trust_gate_results.png")


if __name__ == "__main__":
    main()
