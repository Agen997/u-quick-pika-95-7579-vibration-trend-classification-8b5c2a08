[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Agen997/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Agen997/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# VibeCheck

Classify the trend of an irregularly sampled vibration series and estimate
the onset of any change. Entry for the make.fun bounty
**Vibration Trend Classification and Onset Estimation**.

`main.py` (Python 3.13, standard library only) reads a JSON line
`{"timestamps": [...], "values": [...]}` from a `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Method

All analysis is done in `log10(amplitude)`, where baselines are
multiplicative and cycles/noise are roughly additive:

1. **Floor removal.** Inactive periods log low "floor" readings. In sorted
   log space the floor cluster is separated from the active readings by a
   wide empty gap (>= 0.45 dex); readings below such a gap are excluded.
2. **Glitch removal.** A reading that disagrees with the medians on both
   temporal sides by > 0.9 dex, while those sides agree, is an isolated
   sensor glitch. Daily-cycle peaks are only ~0.6 dex from troughs, so
   they survive.
3. **Insufficient-data rules A/B.** Fewer than 15 active readings, or an
   active span under 14 days, is `insufficient_data` regardless of shape
   (glitches still count, floor readings do not).
4. **Label decision on a binned upper envelope.** Ten equal time bins;
   each bin's level is its 2nd-largest log value. The upper envelope
   tracks the baseline through floor remnants, cycle troughs and
   recurring operating levels, whose mix can move a plain median by
   0.6 dex without any baseline change. A step / hinge / spike fit on
   the bins decides the label, with effect-size floors (a ~12% drift
   stays `no_change`, a ~24% step is a step).
5. **Onset from the raw readings.** Step split for a step, first sustained
   departure of the sliding-window upper envelope for a rise, first
   elevated reading for a spike — always the midpoint between adjacent
   readings, so it lies inside the bracketing interval.
6. **Rule C.** A clear upward departure confined to the last 2–5 active
   readings, inside 7 days by the brief's midpoint measure and with no
   earlier confirmed change, is `insufficient_data`, not a change.

## Local test

Against the kit's 8 public examples with the house scorer:
**8/8 passed, score 100/100** (dev-1 sustained_rise onset 39.27 vs
reference 42.09 — inside the ±4-day bracket; all other onsets within
~0.5 days). Deterministic: two runs produce byte-identical outputs.
A 30,000-point series runs in ~0.3 s of CPU, inside the 1.2 s cap.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```
