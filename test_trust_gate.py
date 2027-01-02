import numpy as np
from trust_gate import simulate, run_filter, cusum_step, CHI2_FIX, CUS_H, T_ATTACK, T_ATTACK_END, GNSS_EVERY


def stats(attack, seed=0):
    s = simulate(seed, attack)
    est, trust, alarm = run_filter(s)
    t = s["t"]
    m = (t >= T_ATTACK) & (t < T_ATTACK_END)
    err = np.linalg.norm(est - s["pos"], axis=1)
    fix = np.arange(len(t)) % GNSS_EVERY == 0
    hit = np.where(alarm & fix & (t >= T_ATTACK))[0]
    return s, err, trust, t[hit[0]] - T_ATTACK if len(hit) else np.inf, m


def test_converges_on_clean_data():
    s, err, trust, _, _ = stats(None)
    assert err[len(err) // 4:].mean() < 4.0          # beats raw GNSS noise (~4.2 m)
    assert trust.min() >= 0 and trust.max() <= 1


def test_no_false_alarms_on_clean_data():
    fa = []
    for seed in range(10):
        s = simulate(seed)
        _, _, alarm = run_filter(s)
        fa.append(alarm[::GNSS_EVERY].mean())
    assert np.mean(fa) < 0.01


def test_carryoff_detected_and_beats_raw():
    lat, gated, raw = [], [], []
    for seed in range(7):                            # median over seeds: one noise draw can be unlucky
        s, err, trust, l, m = stats("carryoff", seed)
        lat.append(l); gated.append(np.sqrt((err[m] ** 2).mean()))
        raw.append(np.sqrt((np.linalg.norm(s["gnss"] - s["pos"], axis=1)[m & (np.arange(len(m)) % GNSS_EVERY == 0)] ** 2).mean()))
    assert np.median(lat) < 30 and np.median(gated) < np.median(raw)


def test_jump_detected_immediately_and_rejected():
    s, err, trust, lat, m = stats("jump")
    assert lat <= 1.0 and err[m].max() < 20 and trust[m][20] < 0.5


def test_jamming_falls_back_to_dead_reckoning():
    s, err, trust, lat, m = stats("jamming")
    assert lat <= 1.0 and trust[m].max() == 0.0 and err[m].max() < 30


def test_recovers_after_jump_and_jamming():
    for a in ("jump", "jamming"):
        s, err, trust, _, _ = stats(a)
        assert err[-100:].mean() < 5 and trust[-1] == 1.0


def test_rollback_reduces_carryoff_lockout_and_leaves_jump_alone():
    def run(attack, rollback):                       # (RMS error in the attack, error at the end), per seed
        out = []
        for seed in range(20):
            s = simulate(seed, attack)
            err = np.linalg.norm(run_filter(s, rollback=rollback)[0] - s["pos"], axis=1)
            m = (s["t"] >= T_ATTACK) & (s["t"] < T_ATTACK_END)
            out.append((np.sqrt((err[m] ** 2).mean()), err[-100:].mean()))
        return np.array(out)
    old, new = run("carryoff", False), run("carryoff", True)
    assert np.median(new[:, 0]) < np.median(old[:, 0])
    assert (new[:, 1] > 10).sum() < (old[:, 1] > 10).sum()
    assert np.median(run("jump", True)[:, 0]) < 1.1 * np.median(run("jump", False)[:, 0])


def cusum_trips(attack, seed):                       # fixes at which the slow test alone is over its limit
    log, c, hits = [], np.zeros(2), []
    run_filter(simulate(seed, attack), slow_test=None, log=log)
    for i, e in enumerate(log):
        if e @ e <= CHI2_FIX:                        # the single-fix gate handles the rest
            c = cusum_step(c, e)
        if np.linalg.norm(c) > CUS_H:
            hits.append(i)
    return np.array(hits)


def test_cusum_sees_slow_ramp():
    lat = []
    for seed in range(9):
        h = cusum_trips("carryoff", seed)
        h = h[(h >= T_ATTACK) & (h < T_ATTACK_END)]
        lat.append(h[0] - T_ATTACK if len(h) else np.inf)
    assert np.median(lat) < 20


def test_cusum_quiet_on_clean_data():
    assert sum(len(cusum_trips(None, seed)) > 0 for seed in range(12)) <= 2   # one hour of flight, about one false trip expected
