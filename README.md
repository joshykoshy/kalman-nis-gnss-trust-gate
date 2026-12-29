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
pytest -q                # 7 tests
python run_eval.py       # table + trust_gate_results.png
```
Files: `trust_gate.py` (simulator, dead reckoning, filter and gate), `run_eval.py`, `test_trust_gate.py`.

**Complexity:** complex

A from-scratch 8-state EKF with a statistical gate and trust score, evaluated over 20 seeds on three attack types, with a pytest suite and a reproducible results plot.

## Results (median of 20 seeds, attack window 100-160 s, RMS position error in metres)
| scenario | gated KF | raw GNSS | pure INS | detection latency | false alarm |
|---|---|---|---|---|---|
| clean | 1.8 | 9.2 | 567.8 | - | 0.37% |
| carry-off (1 m/s ramp) | 14.9 | 30.8 | 255.7 | 18 s | - |
| jump (80 m) | 6.7 | 75.1 | 255.7 | 0 s | - |
| jamming (60 s) | 6.7 | 509.2 (last fix held) | 255.7 | 0 s | - |

![results](trust_gate_results.png)

Plot: `trust_gate_results.png` (error and trust over time for each attack, seed 0).

### Effect of the rewind
80 new seeds (200-279). The rewind length and rule were chosen on other seeds (100-139).

| scenario | RMS error in attack, off -> on (median, m) | over 10 m off at the end, off -> on |
|---|---|---|
| clean | 1.4 -> 1.4 | 0 -> 1 of 80 |
| carry-off | 18.0 -> 10.6 | 48 -> 15 of 80 |
| jump | 6.8 -> 7.1 | 0 -> 0 of 80 |
| jamming | 6.8 -> 6.6 | 0 -> 0 of 80 |

## Known limits (honest)
- Carry-off is the hard case: the filter follows the ramp for about 18 s before the window NIS trips. It then rewinds 20 s and replays the IMU, which halves the raw GNSS error but does not reach the clean figure. Some runs still lock out after the attack (seed 0 in the plot is one).
- The rewind has a price: on clean data a false trip now throws away 20 s of good fixes. This made 1 of 80 clean runs drift away.
- Re-opening the gate trades off against persistent spoofing: while blind, velocity uncertainty grows (`SA_BLIND`) so a true fix can come back in. A held spoof offset would also be re-accepted eventually.
- Simulated data only: constant sensor biases, Gaussian noise, no real TEXBAT or flight logs. The tuning (`SA_PROC`, bias random walks, thresholds) was done on this simulator.

## Ideas to extend it
1. Run it on real data: feed it fixes from a recorded spoofing dataset (e.g. TEXBAT), or PX4 SITL logs, and expose the trust score over MAVLink.
2. Add a CUSUM or sequential probability ratio test next to the window NIS for faster slow-ramp detection, and compare ROC curves.
