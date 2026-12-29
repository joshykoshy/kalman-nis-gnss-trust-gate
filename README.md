# Kalman Trust Gate: IMU-aided GNSS spoof rejection with an NIS test

![Kalman Trust Gate: deciding how far a drone should trust its GPS](docs/cover.png)

A 2D loosely coupled INS/GNSS Kalman filter (NumPy only). The IMU drives the prediction at 10 Hz; a 1 Hz GNSS fix is fused only if its Normalized Innovation Squared (NIS, chi-square) test passes. The test also yields a 0-1 trust score. When trust is low the filter dead-reckons on the IMU. It is the "how far do we trust GPS" stage of a drone spoofing-defence pipeline.

## What it does
An 8-state extended Kalman filter (position, velocity, accelerometer bias, heading, gyro bias) written from scratch in NumPy. Its innovation statistics (a single-fix chi-square gate plus a sliding-window NIS sum) act as a spoofing detector that outputs a continuous trust score and falls back to dead reckoning. It is evaluated against three attacks (slow carry-off, position jump, jamming dropout) for detection latency, false-alarm rate and position error versus raw GNSS and pure INS, over 20 random seeds.

## Run
```
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                # 6 tests
python run_eval.py       # table + trust_gate_results.png
```
Files: `trust_gate.py` (simulator, dead reckoning, filter and gate), `run_eval.py`, `test_trust_gate.py`.

**Complexity:** complex

A from-scratch 8-state EKF with a statistical gate and trust score, evaluated over 20 seeds on three attack types, with a pytest suite and a reproducible results plot.

## Results (median of 20 seeds, attack window 100-160 s, RMS position error in metres)
| scenario | gated KF | raw GNSS | pure INS | detection latency | false alarm |
|---|---|---|---|---|---|
| clean | 1.7 | 9.2 | 567.8 | - | 0.35% |
| carry-off (1 m/s ramp) | 20.9 | 30.8 | 255.7 | 18 s | - |
| jump (80 m) | 6.7 | 75.1 | 255.7 | 0 s | - |
| jamming (60 s) | 6.7 | 509.2 (last fix held) | 255.7 | 0 s | - |

![results](trust_gate_results.png)

Plot: `trust_gate_results.png` (error and trust over time for each attack, seed 0).

## Known limits (honest)
- Carry-off is the hard case: the filter follows the ramp for about 18 s before the window NIS trips, so its error is only about a third lower than raw GNSS. It stays under raw GNSS but is not near the clean figure. For some seeds (e.g. seed 0) the filter absorbs enough of the ramp that it stays locked out after the attack ends and does not recover within the run. Jump and jamming recover once the attack stops.
- Re-opening the gate trades off against persistent spoofing: while blind, velocity uncertainty grows (`SA_BLIND`) so a true fix can come back in. A held spoof offset would also be re-accepted eventually.
- Simulated data only: constant sensor biases, Gaussian noise, no real TEXBAT or flight logs. The tuning (`SA_PROC`, bias random walks, thresholds) was done on this simulator.

## 3 ideas to extend it
1. State rollback: snapshot (x, P) every second and, on alarm, restore the state from before the window and replay the IMU. That removes the contamination from the ramp and fixes the carry-off lock-out.
2. Run it on real data: feed it fixes from a recorded spoofing dataset (e.g. TEXBAT), or PX4 SITL logs, and expose the trust score over MAVLink.
3. Add a CUSUM or sequential probability ratio test next to the window NIS for faster slow-ramp detection, and compare ROC curves.
