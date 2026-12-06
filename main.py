"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per .in file in MAKEFUN_INPUT_DIR (default /input)
with keys "timestamps" (elapsed days, strictly increasing) and "values"
(positive amplitudes), and writes one JSON line per matching .out file in
MAKEFUN_OUTPUT_DIR with keys "label" and "onset_time".

Method (all in log space, fully deterministic):
  1. Split inactive floor readings from active readings with a log-gap
     cluster test (a floor cluster is well separated and either interleaved
     in time with the active readings or far below them).
  2. Drop isolated single-point glitches (both neighbours agree the level
     returns immediately).
  3. Apply the data-sufficiency rules A and B on the active readings.
  4. Build robust time-binned medians of the clean active series, estimate
     the pre-change baseline and its noise, and look for a departure.
  5. A tail-only departure of 2-5 elevated readings is insufficient data
     (rule C); any detected change must pass the confirmation counts/spans.
  6. Classify the shape (spike recovery / still rising / flat plateau) and
     estimate onset with a three-segment fit over fine time bins
     (baseline, intermediate level, rising line), anchored to the first
     sustained departure from the baseline.
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


def split_floor(times, logs):
    """Return indices of active readings, dropping the inactive floor.

    Work on sorted log values: a candidate split is a gap of at least 0.4
    in log space.  The lower side is a floor when its readings are
    interleaved in time with the upper side (inactive periods come and go),
    or when it sits far below the upper level (a long off period followed
    by switch-on), or when it is tiny in absolute terms with a clear gap.
    """
    n = len(logs)
    order = sorted(range(n), key=lambda i: logs[i])
    svals = [logs[i] for i in order]
    cands = []
    for i in range(n - 1):
        gap = svals[i + 1] - svals[i]
        if gap >= 0.4:
            cands.append((gap, i))
    cands.sort(key=lambda c: -c[0])
    for _gap, i in cands:
        thr = 0.5 * (svals[i] + svals[i + 1])
        lower = [k for k in range(n) if logs[k] <= thr]
        upper = [k for k in range(n) if logs[k] > thr]
        if len(lower) == 0 or len(upper) == 0:
            continue
        if len(lower) > 0.6 * n:
            continue
        lo_max = max(logs[k] for k in lower)
        hi_med = median([logs[k] for k in upper])
        ratio = hi_med - lo_max  # log ratio upper-median / lower-max
        spread = max(logs[k] for k in lower) - min(logs[k] for k in lower)
        first_hi = min(times[k] for k in upper)
        after = sum(1 for k in lower if times[k] > first_hi)
        interleaved = after >= max(2, 0.1 * len(lower))
        floor = False
        if interleaved and ratio > 0.7:
            floor = True
        elif ratio > math.log(6.0) and spread > 0.7:
            floor = True
        elif ratio > math.log(12.0):
            floor = True
        elif lo_max <= math.log(0.12) and ratio > math.log(3.0):
            floor = True
        if floor:
            return upper
    return list(range(n))


def drop_glitches(times, logs):
    """Drop isolated single readings far from both agreeing neighbours."""
    n = len(logs)
    keep = [True] * n
    for i in range(n):
        left = logs[max(0, i - 2):i]
        right = logs[i + 1:i + 3]
        if left and right:
            ref_l = median(left)
            ref_r = median(right)
            if abs(ref_l - ref_r) > 0.35:
                continue
            ref = 0.5 * (ref_l + ref_r)
            if abs(logs[i] - ref) > 0.6:
                keep[i] = False
        elif len(left) == 2 or len(right) == 2:
            ref = median(left if left else right)
            if abs(logs[i] - ref) > 0.7:
                keep[i] = False
    return [i for i in range(n) if keep[i]]


def build_bins(times, logs, width):
    """Time-binned medians of log values; returns (centres, medians)."""
    if not times:
        return [], []
    t0 = times[0]
    buckets = {}
    for t, y in zip(times, logs):
        b = int((t - t0) / width)
        buckets.setdefault(b, []).append((t, y))
    centres, meds = [], []
    for b in sorted(buckets):
        pts = buckets[b]
        centres.append(median([p[0] for p in pts]))
        meds.append(median([p[1] for p in pts]))
    return centres, meds


def _bin_sigma(times, logs, width):
    """Median within-bin MAD of log values (bins with >= 2 readings).

    Measuring noise inside short time bins keeps slow level wobbles and
    recurring operating levels out of the noise estimate.
    """
    t0 = times[0]
    buckets = {}
    for t, y in zip(times, logs):
        buckets.setdefault(int((t - t0) / width), []).append(y)
    mads = []
    for pts in buckets.values():
        if len(pts) >= 2:
            m = median(pts)
            mads.append(median([abs(p - m) for p in pts]))
    if not mads:
        return 0.05
    return min(0.30, max(0.03, 1.4826 * median(mads)))


def _departure_time(centres, meds, base, thr_det, fw):
    """Interpolated crossing of a clear departure level on fine bins.

    The level sits above the detection threshold so ordinary operating
    level wobble does not trigger it, and the crossing is only
    interpolated when the two bracketing bins are close in time -- never
    across a long sampling gap.  Returns None when no bin departs.
    Used as an anchor so a wild fit cannot land far from where the
    level actually left the baseline.
    """
    level = base + max(thr_det, 0.25)
    for k in range(1, len(meds)):
        if meds[k] > level and (k + 1 >= len(meds) or meds[k + 1] > level):
            lo_c, lo_m = centres[k - 1], meds[k - 1]
            hi_c, hi_m = centres[k], meds[k]
            if hi_c - lo_c > 3.0 * fw or hi_m <= lo_m:
                return hi_c
            f = (level - lo_m) / (hi_m - lo_m)
            f = min(1.0, max(0.0, f))
            return lo_c + f * (hi_c - lo_c)
    return None


def _fit3(centres, meds):
    """Three-segment fit over bins; returns the onset estimate or None.

    Segments: flat baseline, flat intermediate level, then a line.  The
    intermediate level absorbs slow operating-level wobble so it cannot
    pull the onset back.  A step is baseline -> plateau with the line
    staying flat, so its onset is the first break; a rise continues
    into a rising line, so its onset is the second break, unless the
    first break is itself a large jump (a two-stage rise).
    """
    nb = len(centres)
    if nb < 6:
        return None
    # Despike single-bin excursions (a brief restart transient): a bin
    # far from both agreeing neighbours is replaced by their median.
    meds = list(meds)
    for k in range(1, nb - 1):
        ref = 0.5 * (meds[k - 1] + meds[k + 1])
        if abs(meds[k - 1] - meds[k + 1]) < 0.2 and abs(meds[k] - ref) > 0.35:
            meds[k] = ref
    px = [0.0] * (nb + 1)
    py = [0.0] * (nb + 1)
    pxx = [0.0] * (nb + 1)
    pxy = [0.0] * (nb + 1)
    pyy = [0.0] * (nb + 1)
    for i in range(nb):
        px[i + 1] = px[i] + centres[i]
        py[i + 1] = py[i] + meds[i]
        pxx[i + 1] = pxx[i] + centres[i] * centres[i]
        pxy[i + 1] = pxy[i] + centres[i] * meds[i]
        pyy[i + 1] = pyy[i] + meds[i] * meds[i]

    def const_cost(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = py[b] - py[a]
        return (pyy[b] - pyy[a]) - s * s / n

    def line_cost(a, b):
        n = b - a
        if n < 2:
            return 0.0
        sx = px[b] - px[a]
        sy = py[b] - py[a]
        sxx = pxx[b] - pxx[a]
        sxy = pxy[b] - pxy[a]
        syy = pyy[b] - pyy[a]
        den = n * sxx - sx * sx
        if abs(den) < 1e-12:
            return syy - sy * sy / n
        bb = (n * sxy - sx * sy) / den
        aa = (sy - bb * sx) / n
        return (syy - 2 * aa * sy - 2 * bb * sxy + n * aa * aa
                + 2 * aa * bb * sx + bb * bb * sxx)

    cands = []
    for i in range(2, nb - 2):
        c1 = (py[i] - py[0]) / i
        for j in range(i + 1, nb - 1):
            c2 = (py[j] - py[i]) / (j - i)
            if c2 < c1 - 0.05:
                continue
            n2 = nb - j
            sx = px[nb] - px[j]
            sy = py[nb] - py[j]
            sxx = pxx[nb] - pxx[j]
            sxy = pxy[nb] - pxy[j]
            den = n2 * sxx - sx * sx
            if abs(den) < 1e-12:
                slope = 0.0
                line_start = sy / n2
            else:
                slope = (n2 * sxy - sx * sy) / den
                aa = (sy - slope * sx) / n2
                line_start = aa + slope * centres[j]
            if line_start < c1 - 0.15:
                continue
            sse = const_cost(0, i) + const_cost(i, j) + line_cost(j, nb)
            tau1 = 0.5 * (centres[i - 1] + centres[i])
            tau2 = 0.5 * (centres[j - 1] + centres[j])
            rise = slope * (centres[-1] - centres[j])
            if rise > 0.25 and (c2 - c1) <= 0.35:
                onset = tau2
            else:
                onset = tau1
            cands.append((sse, onset))
    if not cands:
        return None
    best_sse = min(s for s, _ in cands)
    # A flat pre-period fits a break anywhere in it, so among near-best
    # fits take the latest onset: the level stays at baseline until it
    # actually departs.
    return max(o for s, o in cands if s <= 1.1 * best_sse)


def _onset_3seg(times, logs, base, thr_det):
    """Onset from a three-segment fit over fine time bins, anchored to
    the first sustained departure from the baseline.  Very long series
    are fitted on coarse bins first and refined in a window, keeping
    the grid search small enough for the time cap.
    """
    span = times[-1] - times[0]
    fw = min(4.0, max(1.0, span / 48.0))
    centres, meds = build_bins(times, logs, fw)
    nb = len(centres)
    if nb < 6:
        return centres[0] if centres else times[0]
    if nb > 150:
        cw = span / 60.0
        cc, cm = build_bins(times, logs, cw)
        tau_c = _fit3(cc, cm)
        onset = None
        if tau_c is not None:
            win = [(c, m) for c, m in zip(centres, meds)
                   if tau_c - 3 * cw <= c <= tau_c + 3 * cw]
            if len(win) >= 6:
                onset = _fit3([p[0] for p in win], [p[1] for p in win])
        if onset is None:
            onset = tau_c if tau_c is not None else centres[0]
    else:
        onset = _fit3(centres, meds)
        if onset is None:
            onset = centres[0]
    dep = _departure_time(centres, meds, base, thr_det, fw)
    if dep is not None and abs(onset - dep) > 6.0:
        onset = dep
    return onset


def classify(times, values):
    n = len(times)
    logs = [math.log(v) for v in values]

    # --- active / floor split -------------------------------------------
    act = split_floor(times, logs)
    # A series with no reading above the floor band at all has no active
    # readings: a single low cluster is the inactive floor, not a level.
    if len(act) == n and median(values) < 0.12 and max(values) < 0.2:
        return "insufficient_data", None
    at = [times[i] for i in act]
    ay = [logs[i] for i in act]

    # --- rules A and B (full active readings, glitches included) --------
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # --- de-glitch for shape work ---------------------------------------
    keep = drop_glitches(at, ay)
    ct = [at[i] for i in keep]
    cy = [ay[i] for i in keep]
    if len(ct) < 15:
        return "insufficient_data", None

    # --- binned robust baseline -----------------------------------------
    span = ct[-1] - ct[0]
    width = min(7.0, max(2.0, span / 24.0))
    centres, meds = build_bins(ct, cy, width)
    if len(centres) < 3:
        return "no_change", None
    base = median(meds[:8])
    end_level = median(meds[-3:])
    peak = max(meds)
    sigma = _bin_sigma(ct, cy, width)
    thr_det = max(0.15, min(2.5 * sigma, 0.30))
    thr_tail = max(0.25, 2.0 * sigma)
    # Second pass: a cleaner baseline from the bins before the first
    # departure, so a brief early restart transient cannot inflate it.
    j0 = next((i for i, m in enumerate(meds) if m > base + thr_det), None)
    if j0 is not None and j0 >= 3:
        base = median(meds[:j0])

    # --- rule C: tail-only departure of 2-5 elevated readings -----------
    tail = []
    for i in range(len(ct) - 1, -1, -1):
        if cy[i] > base + thr_tail:
            tail.append(i)
        else:
            break
    tail.reverse()
    if 2 <= len(tail) <= 5:
        # Any earlier confirmed departure overrides C; check by looking
        # for a bin above threshold strictly before the tail starts.
        tail_start = ct[tail[0]]
        earlier = any(c < tail_start and m > base + thr_det
                      for c, m in zip(centres, meds))
        if not earlier:
            return "insufficient_data", None

    # --- any clear departure at all? ------------------------------------
    if peak - base <= thr_det:
        return "no_change", None

    # --- onset estimate --------------------------------------------------
    onset = _onset_3seg(ct, cy, base, thr_det)
    onset = min(max(onset, times[0]), times[-1])

    # --- confirmation: counts and spans around the onset -----------------
    pre = [t for t in ct if t < onset]
    post = [t for t in ct if t >= onset]
    if len(pre) < 6 or (len(pre) > 1 and pre[-1] - pre[0] < 10.0):
        return "insufficient_data", None
    if len(post) < 7 or (len(post) > 1 and post[-1] - post[0] < 14.0):
        return "insufficient_data", None

    # --- shape classification --------------------------------------------
    # spike: peak far above baseline, end back near baseline, and a
    # genuine multi-reading, multi-day elevation shortly after onset.
    if peak - base > thr_det and end_level - base < 0.5 * (peak - base):
        elev = [(t, y) for t, y in zip(ct, cy)
                if onset <= t <= onset + 14.0 and y > base + thr_det]
        if len(elev) >= 3 and elev[-1][0] - elev[0][0] >= 2.5:
            return "spike_recovery", round(onset, 4)

    if end_level - base > thr_det:
        # still rising at the end, or flat plateau after the transition?
        post_bins = [(c, m) for c, m in zip(centres, meds) if c >= onset]
        if len(post_bins) >= 2:
            mid = 0.5 * (onset + ct[-1])
            first = [m for c, m in post_bins if c < mid]
            second = [m for c, m in post_bins if c >= mid]
            if first and second:
                rise = median(second) - median(first)
                if rise > max(0.12, 1.5 * sigma):
                    return "sustained_rise", round(onset, 4)
        return "step_stable", round(onset, 4)

    # Peak high but the level ends near baseline without a real spike:
    # a restart transient or other temporary effect.
    return "no_change", None


def run():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir))
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        label, onset = "insufficient_data", None
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    run()
