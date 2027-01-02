"""IMU-aided GNSS Kalman filter with an NIS trust gate (2D, NumPy only)."""
import numpy as np

DT, T_END, GNSS_EVERY = 0.1, 300.0, 10   # 10 Hz IMU, 1 Hz GNSS
SIG_GNSS, SIG_ACC, SIG_GYRO = 3.0, 0.05, 0.002
ACC_BIAS, GYRO_BIAS = 0.02, 0.0005
CHI2_FIX = 13.82          # chi2(2 dof) 99.9% : single-fix gate
WIN = 10                  # fixes in sliding NIS window (2*WIN dof)
DOF = 2 * WIN
W_LO, W_HI = DOF + 1.6 * (2 * DOF) ** .5, DOF + 4 * (2 * DOF) ** .5  # window NIS sum: trust 1 below W_LO, 0 above W_HI (~chi2 99.9%)
CUS_K, CUS_H = 1.0, 5.15  # vector CUSUM on the whitened innovation: drift and trip limit (from ramp_study.py)
T_ATTACK, T_ATTACK_END = 100.0, 160.0   # attack window (s)
SA_BLIND = 0.1            # extra accel noise (m/s^2) while the gate is closed
ROLLBACK = 20             # fixes (s) to rewind when the slow test trips; covers the usual 1 m/s carry-off latency
SA_PROC = 0.03            # accel process noise std (m/s^2)


def rot(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s], [s, c]])


def simulate(seed=0, attack=None, ramp=1.0):
    """Return dict: truth, IMU (acc_body, gyro), GNSS fixes (NaN = none), t.
    attack in {None, 'carryoff', 'jump', 'jamming'}; ramp is the carryoff speed (m/s)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, T_END, DT)
    n = len(t)
    psi_dot = 0.04 * np.cos(2 * np.pi * t / 50)
    psi = np.cumsum(psi_dot) * DT
    speed = 15 + 2 * np.sin(2 * np.pi * t / 40)
    vel = np.c_[speed * np.cos(psi), speed * np.sin(psi)]
    pos = np.cumsum(vel, axis=0) * DT
    acc_e = np.vstack([(vel[1:] - vel[:-1]) / DT, np.zeros((1, 2))])
    acc_b = np.array([rot(-p) @ a for p, a in zip(psi, acc_e)])
    # sensor errors: noise + constant bias (random sign per run)
    acc_m = acc_b + rng.normal(0, SIG_ACC, (n, 2)) + ACC_BIAS * rng.choice([-1, 1], 2)
    gyro_m = psi_dot + rng.normal(0, SIG_GYRO, n) + GYRO_BIAS * rng.choice([-1, 1])
    gnss = np.full((n, 2), np.nan)
    idx = np.arange(0, n, GNSS_EVERY)
    gnss[idx] = pos[idx] + rng.normal(0, SIG_GNSS, (len(idx), 2))
    on = (t >= T_ATTACK) & (t < T_ATTACK_END)
    if attack == "carryoff":      # slow ramp, drags the fix away
        gnss += np.outer(np.where(on, ramp * (t - T_ATTACK), 0), [0.8, 0.6])
    elif attack == "jump":        # sudden 80 m offset, held
        gnss += np.outer(on * 80.0, [0.8, 0.6])
    elif attack == "jamming":     # no fixes during the attack window
        gnss[on] = np.nan
    return dict(t=t, pos=pos, vel=vel, psi0=psi[0], acc=acc_m, gyro=gyro_m, gnss=gnss, attack=attack)


def dead_reckon(sim):
    """Pure INS from the true initial state."""
    psi = sim["psi0"] + np.cumsum(sim["gyro"]) * DT
    a = np.array([rot(p) @ ab for p, ab in zip(psi, sim["acc"])])
    v = sim["vel"][0] + np.cumsum(a, axis=0) * DT
    return sim["pos"][0] + np.cumsum(v, axis=0) * DT


def cusum_step(c, e, k=CUS_K):
    """Add whitened innovation e to the running vector c, then shrink its length by k (last axis = x, y).
    Noise points everywhere and cancels; a ramp pushes the same way fix after fix, so c grows."""
    c = c + e
    return c * np.maximum(0, 1 - k / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-12))


def run_filter(sim, gate=True, rollback=True, slow_test="cusum", log=None):
    """Loosely coupled KF: IMU predict @10 Hz, GNSS update @1 Hz gated by NIS.
    Returns est pos (n,2), trust (n,), alarm (n,) bool (True = fix rejected/missing).
    slow_test: 'cusum', 'window' (the older NIS window trip) or None (single-fix gate only).
    log: optional list that receives the whitened innovation of every fix.
    rollback: when the slow test trips, rewind ROLLBACK fixes and replay the IMU without GNSS,
    so fixes that were fused before the alarm no longer bend the state. Past estimates are not rewritten."""
    n = len(sim["t"])
    # state: [pos(2), vel(2), accel bias body(2), heading, gyro bias]
    x = np.r_[sim["pos"][0], sim["vel"][0], 0.0, 0.0, sim["psi0"], 0.0]
    P = np.diag([SIG_GNSS**2] * 2 + [0.5**2] * 2 + [0.05**2] * 2 + [0.01**2, 0.002**2])
    sa, sb, sg = SA_PROC, 2e-5, 2e-5                  # accel noise, accel-bias RW, gyro-bias RW
    G = np.zeros((8, 2)); G[0, 0] = G[1, 1] = DT**2 / 2; G[2, 0] = G[3, 1] = DT
    Q = sa**2 * G @ G.T + np.diag([0, 0, 0, 0, sb**2 * DT, sb**2 * DT, (SIG_GYRO * DT) ** 2, sg**2 * DT])
    H = np.eye(2, 8); Rm = np.eye(2) * SIG_GNSS**2
    est, trust, alarm = np.zeros((n, 2)), np.ones(n), np.zeros(n, bool)
    nis_hist, cur_trust, cur_alarm, tripped = [], 1.0, False, False
    c, held = np.zeros(2), 0                           # CUSUM vector, fixes since it tripped

    def predict(x, P, k, blind):
        R = rot(x[6])
        dR = np.array([[-R[1, 0], -R[0, 0]], [R[0, 0], -R[1, 0]]])
        u = sim["acc"][k] - x[4:6]
        a = R @ u
        F = np.eye(8); F[0, 2] = F[1, 3] = DT
        F[2:4, 4:6] = -R * DT; F[0:2, 4:6] = -R * DT**2 / 2
        F[2:4, 6] = dR @ u * DT; F[0:2, 6] = dR @ u * DT**2 / 2
        F[6, 7] = -DT
        x = np.r_[x[:2] + x[2:4] * DT + a * DT**2 / 2, x[2:4] + a * DT, x[4:6],
                  x[6] + (sim["gyro"][k] - x[7]) * DT, x[7]]
        P = F @ P @ F.T + Q
        if blind:                                      # velocity uncertainty grows so a true fix can re-open the gate
            P[2, 2] += SA_BLIND**2 * DT**2; P[3, 3] += SA_BLIND**2 * DT**2
        return x, P

    past = []                                          # (k, x, P) after each of the last ROLLBACK fixes
    for k in range(n):
        x, P = predict(x, P, k, cur_alarm)
        z = sim["gnss"][k]
        if k % GNSS_EVERY == 0:
            if np.isnan(z[0]):                         # jammed: no fix at all
                cur_trust, cur_alarm = 0.0, True
            else:
                y = z - H @ x
                S = H @ P @ H.T + Rm
                nis = float(y @ np.linalg.solve(S, y))
                e = np.linalg.solve(np.linalg.cholesky(S), y)   # whitened: unit variance, direction kept
                if log is not None:
                    log.append(e)
                nis_hist = (nis_hist + [nis])[-WIN:]
                w = sum(nis_hist) * WIN / len(nis_hist)
                was_tripped = tripped
                if slow_test == "cusum":
                    held += 1
                    if tripped:                        # the window decides when to re-open: blind drift also pushes one way and would hold the CUSUM up
                        tripped = held < WIN or w > W_HI
                    elif nis <= CHI2_FIX:              # fixes the gate rejects are not fused, so they are no evidence of a slow drag
                        c = cusum_step(c, e)
                        if np.linalg.norm(c) > CUS_H:
                            tripped, held, c = True, 0, np.zeros(2)
                    slow = True
                    cur_trust = 0.0 if tripped or nis > CHI2_FIX else float(np.clip(2 - 2 * np.linalg.norm(c) / CUS_H, 0, 1))
                else:
                    cur_trust = float(np.clip((W_HI - w) / (W_HI - W_LO), 0, 1))
                    tripped = slow_test == "window" and cur_trust == 0.0
                    slow = w - nis * WIN / len(nis_hist) > W_LO   # suspicious even without this fix: bad fixes were already fused (a jump is not)
                if gate and rollback and tripped and not was_tripped and past and slow:
                    k0, x, P = past[0]
                    for j in range(k0 + 1, k + 1):
                        x, P = predict(x, P, j, True)
                    past = []
                cur_alarm = nis > CHI2_FIX or tripped
                if not gate or not cur_alarm:          # fuse only trusted fixes
                    K = P @ H.T @ np.linalg.inv(S)
                    x = x + K @ y
                    P = (np.eye(8) - K @ H) @ P
            past = (past + [(k, x, P)])[-ROLLBACK:]
        est[k], trust[k], alarm[k] = x[:2], cur_trust, cur_alarm
    return est, trust, alarm
