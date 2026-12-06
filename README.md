# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Tuapaaas/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Tuapaaas/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

`main.py` (Python 3.13, standard library only) reads one irregularly sampled
vibration series and classifies its trend, estimating when the baseline
changed: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`.

It works in log space: it splits inactive floor readings from active ones
with a log-gap cluster test, drops isolated single-point glitches, applies
the data-sufficiency rules (at least 15 active readings spanning at least
14 days), builds robust time-binned medians of the clean active series,
and classifies the shape from the post-onset trajectory. Onset comes from
a three-segment fit (flat baseline, flat intermediate level, rising line)
over fine time bins, anchored to the first sustained departure from the
baseline. The intermediate level absorbs recurring operating levels and
daily/weekly cycles so they cannot pull the onset back; restart
transients and isolated glitches are ignored.

Run it with `MAKEFUN_INPUT_DIR` holding one `.in` file and
`MAKEFUN_OUTPUT_DIR` for the matching `.out` file. Deterministic, and
well under the 1.2 s cap even for 30,000 points.

Development examples: 8/8 pass the kit's checker.
