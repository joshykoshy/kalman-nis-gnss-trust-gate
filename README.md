# Kalman Trust Gate: IMU-aided GNSS spoof rejection with an NIS test

![Kalman Trust Gate: deciding how far a drone should trust its GPS](docs/cover.png)

GPS can be faked, and a drone that believes a fake position will fly to the wrong place. I built this filter to decide how far a drone should trust each GPS fix. When a fix does not agree with the motion sensors, the filter ignores it and keeps flying on those sensors until GPS makes sense again.

It connects to my final-year thesis at the University of Wollongong in Dubai, which is about drones that notice GPS spoofing and keep navigating.

## How it works
It is a 2D loosely coupled INS/GNSS filter that uses only NumPy. The IMU (motion sensor) drives the prediction at 10 Hz. A 1 Hz GNSS fix is used only if it passes a Normalized Innovation Squared (NIS, chi-square) test. A trust score from 0 to 1 falls as signs of spoofing build up. When it reaches 0, the filter dead-reckons on the IMU.

The filter is an 8-state extended Kalman filter (position, velocity, accelerometer bias, heading, gyro bias) written from scratch. Two tests on its innovations act as a spoofing detector that outputs a continuous trust score and falls back to dead reckoning:
- **Single-fix gate:** a chi-square test that rejects any one fix that is too far off. This catches jumps.
- **Slow test:** a CUSUM (running sum) of the whitened innovation vectors. Noise points in all directions and cancels out, but a slow ramp pushes the same way fix after fix, so the sum grows. This catches slow carry-offs. After it trips, a sliding-window NIS sum decides when GPS may be used again.

I tested it against three attacks (slow carry-off, position jump, jamming dropout) for detection latency, false-alarm rate and position error versus raw GNSS and pure INS, over 20 random seeds.

## Run
```
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                # 9 tests
python run_eval.py       # table + trust_gate_results.png
python ramp_study.py     # slow-ramp study + ramp_roc.png (about 6 minutes, 6 processes)
```
Files: `trust_gate.py` (simulator, dead reckoning, filter and gate), `run_eval.py`, `ramp_study.py` (detector comparison), `test_trust_gate.py`. The printed tables are saved in `eval_output.txt` and `ramp_study_output.txt`.

## Results (median of 20 seeds, attack window 100-160 s, RMS position error in metres)
| scenario | gated KF | raw GNSS | pure INS | detection latency | false alarm |
|---|---|---|---|---|---|
| clean | 1.7 | 9.2 | 567.8 | - | 0.20% |
| carry-off (1 m/s ramp) | 9.3 | 30.8 | 255.7 | 11.5 s | - |
| jump (80 m) | 6.7 | 75.1 | 255.7 | 0 s | - |
| jamming (60 s) | 6.7 | 509.2 (last fix held) | 255.7 | 0 s | - |

![results](trust_gate_results.png)

Plot: `trust_gate_results.png` (error and trust over time for each attack, seed 0).

The false alarm column is the share of clean fixes that were rejected.

### Catching slow ramps sooner
My first slow test was the sliding-window NIS sum. It ignores direction, so I compared it with the vector CUSUM at the same false-alarm rate. A false alarm here is one false trip of the slow test in clean flight. Both tests read the same innovations, and fixes that the single-fix gate rejects are hidden from both, so neither gets credit for what the gate caught.

I chose the settings (drift 1.0, limit 5.15) on seeds 100-139 and clean seeds 1000-2499. The results below are from 80 other seeds (200-279) and 117 hours of other clean flight (seeds 5000-6499).

| slow test | false trips | 0.5 m/s ramp | 1 m/s ramp | 2 m/s ramp |
|---|---|---|---|---|
| window NIS (old) | 139 (1.19 per hour) | 69 of 80 missed | 18 s, 3 missed | 42 of 80 missed |
| vector CUSUM (new) | 137 (1.17 per hour) | 45 of 80 missed | 11 s, 0 missed | 7 s, 18 missed |

Times are median latency, and "missed" means no trip before the attack ended. Where more than half were missed there is no median. At 2 m/s every missed run was already shut out by the single-fix gate. If I leave the rejected fixes in, no 2 m/s run is missed and the medians are 7 s (old) and 6 s (new).

I also tried a CUSUM on the plain NIS value. It was no better than the window at 0.5 and 1 m/s.

![ROC-style plot of slow-ramp detection](ramp_roc.png)

The dots mark the settings used in the tables.

### Effect on the whole filter
When the slow test trips, the filter goes back 20 s and replays the motion sensors without GPS. Same 80 seeds (200-279), old slow test -> new slow test, both with the rewind:

| scenario | RMS error (median, m) | over 10 m off at the end |
|---|---|---|
| clean | 1.7 -> 1.7 | 1 -> 0 of 80 |
| carry-off 0.5 m/s | 16.2 -> 16.0 | 67 -> 45 of 80 |
| carry-off 1 m/s | 10.6 -> 9.1 | 15 -> 5 of 80 |
| carry-off 2 m/s | 9.7 -> 8.3 | 1 -> 0 of 80 |
| jump | 7.1 -> 6.8 | 0 -> 0 of 80 |
| jamming | 6.6 -> 6.8 | 0 -> 0 of 80 |

RMS error is over the attack window, or the whole run for clean. The rewind still matters: without it the new test leaves 29 of 80 runs over 10 m off after a 1 m/s carry-off, instead of 5.

80 clean runs are too few to see rare failures, so I also ran 2000. Here the new test is worse: clean runs that ended more than 10 m off went from 9 to 12 of 1000 on seeds 5000-5999, and from 2 to 17 of 1000 on seeds 1000-1999 (part of the set I used to choose the limit).

## Known limits
- Carry-off is still the hard case. At 1 m/s the filter follows the ramp for about 11 s before the slow test trips. At 0.5 m/s more than half the attacks are never caught by the slow test.
- A false trip costs more than before. It throws away 20 s of good fixes and keeps GPS out for at least 10 more, and some clean runs then drift too far to let GPS back in (see the 2000 clean runs above).
- The CUSUM relies on GPS noise being independent from fix to fix, as it is in my simulator. Real GPS errors drift slowly (multipath, atmosphere), which looks like a slow ramp, so the limit would have to be set again on real data.
- Re-opening the gate trades off against persistent spoofing: while blind, velocity uncertainty grows (`SA_BLIND`) so a true fix can come back in. A held spoof offset would also be re-accepted eventually.
- Simulated data only: constant sensor biases, Gaussian noise, no real TEXBAT or flight logs. I did the tuning (`SA_PROC`, bias random walks, thresholds) on this simulator.

## What I want to try next
1. Run it on real data: feed it fixes from a recorded spoofing dataset (e.g. TEXBAT), or PX4 SITL logs, and expose the trust score over MAVLink.
2. Make a false trip cheaper, so that a clean flight can always let GPS back in.
3. Rewind to the point where the CUSUM started to grow instead of always 20 s, so less of a slow ramp stays in the state.
