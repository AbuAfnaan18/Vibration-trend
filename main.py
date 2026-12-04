"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
$MAKEFUN_INPUT_DIR/<stem>.in and writes one JSON line
{"label": ..., "onset_time": ...} to $MAKEFUN_OUTPUT_DIR/<stem>.out.

Standard library only. Deterministic. O(n log n).

Method
------
1. Floor split: inactive periods log very low "floor" readings. Among
   the log-gaps between consecutive sorted values that pass the
   guards (lower side < 60% of readings, lower max <= 0.5 and below
   half the overall median), the highest lower value is the split;
   the rest are the active readings. An all-floor guard (median
   <= 0.2 with a wide spread) returns insufficient_data first.
2. Rules A/B on the active set (count < 15, or span < 14 days).
3. Isolated glitches are removed (deviation from a rolling median).
4. The log series is smoothed with a rolling trimmed mean that is
   time-aware (window is +/-4 readings AND +/-4 days), so a step
   is not smeared backwards across a long inactive gap.
5. A discontinuous two-line fit locates the change region; time-aware
   local level scores (3-day and 7-day half-windows, found with
   bisect) measure abruptness. A change is real when a local score
   and the quarter-to-quarter end-level shift agree, or when one of
   them is very large -- a lone noise burst cannot pass both.
6. Anchor: the first index in the middle 80% of the series whose
   7-day level score reaches 80% of its maximum. Onset is the first
   sustained crossing (forward 2-day median of the raw cleaned
   values) of a point 60% of the way from the local pre level to
   the local post level (14-day time windows). For a continuing
   rise, the onset is the median of three estimators -- a walk-back
   from the anchor, a forward-slope onset, and a record onset
   (first level above the first-quarter 90th percentile + 0.05) --
   with the slope onset dropped when the other two agree but it
   does not (a plateau between two stages).
7. Rule C catches a tail-only departure of 2-5 readings whose whole
   tail median sits well above the baseline.
8. The change is classified from the post-onset shape (time-based
   pre and early-post levels): a peak far above a tail that returns
   near the baseline is a spike; a tail far above the baseline that
   keeps rising is a sustained rise; a tail far above the baseline
   that flattens is a step.
"""

import bisect
import json
import math
import os


def _med_slice(a, lo, hi):
    """Median of a[lo:hi] (one sorted copy)."""
    n = hi - lo
    if n <= 0:
        return 0.0
    b = sorted(a[lo:hi])
    m = n // 2
    if n % 2:
        return b[m]
    return 0.5 * (b[m - 1] + b[m])


def median(a):
    n = len(a)
    if n == 0:
        return 0.0
    b = sorted(a)
    m = n // 2
    if n % 2:
        return b[m]
    return 0.5 * (b[m - 1] + b[m])


def mad(a, c=1.4826):
    if not a:
        return 0.0
    m = median(a)
    return c * median([abs(x - m) for x in a])


def floor_threshold(values):
    """Threshold separating low inactive 'floor' readings, or None.

    Among the log-gaps that pass the guards, take the one with the
    highest lower value: the largest single gap can sit *inside* a
    sparse floor range (a few very low readings), while the true
    floor/active boundary is the highest gap that still separates a
    small low group from the bulk."""
    s = sorted(values)
    n = len(s)
    med = median(s)
    best_thr = None
    for j in range(n - 1):
        if s[j] <= 0.0:
            continue
        if j + 1 >= 0.6 * n:
            break
        if s[j + 1] / s[j] < 1.5:
            continue
        if s[j] > 0.5 or s[j] >= 0.5 * med:
            continue
        if best_thr is None or s[j] > best_thr:
            best_thr = s[j]
    return best_thr


def remove_glitches(t, y):
    """Drop isolated readings far from a rolling median of log values."""
    n = len(y)
    if n < 7:
        return t, y
    med = []
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        med.append(median(y[lo:hi]))
    resid = [y[i] - med[i] for i in range(n)]
    thr = max(0.5, 6.0 * mad(resid))
    tc = [t[i] for i in range(n) if abs(resid[i]) <= thr]
    yc = [y[i] for i in range(n) if abs(resid[i]) <= thr]
    return tc, yc


def smooth(t, y, win=9):
    """Rolling trimmed mean of log values (drop 2 low / 2 high).

    The window is +-win//2 readings AND +-4 days, so a step is never
    smeared backwards across a long inactive gap.
    """
    n = len(y)
    h = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        while lo < i and t[i] - t[lo] > 4.0:
            lo += 1
        while hi - 1 > i and t[hi - 1] - t[i] > 4.0:
            hi -= 1
        w = sorted(y[lo:hi])
        k = len(w)
        drop = 2 if k >= 7 else (1 if k >= 5 else 0)
        core = w[drop:k - drop] if k - 2 * drop >= 1 else w
        out.append(sum(core) / len(core))
    return out


def two_line_scan(tt, s):
    """Discontinuous two-line fit: pre=[0,b) and post=[b,m) linear in time.

    Returns (b, jump, pre_slope, post_slope) where jump is the fitted
    post level minus pre level at the breakpoint (log units).
    """
    m = len(s)
    px = [0.0] * (m + 1)
    px2 = [0.0] * (m + 1)
    py = [0.0] * (m + 1)
    pxy = [0.0] * (m + 1)
    py2 = [0.0] * (m + 1)
    for i in range(m):
        x = tt[i]
        y = s[i]
        px[i + 1] = px[i] + x
        px2[i + 1] = px2[i] + x * x
        py[i + 1] = py[i] + y
        pxy[i + 1] = pxy[i] + x * y
        py2[i + 1] = py2[i] + y * y

    def lin(a, b):
        n = b - a
        if n <= 1:
            return 0.0, 0.0, (py[b] - py[a]) / n if n else 0.0
        sx = px[b] - px[a]
        sx2 = px2[b] - px2[a]
        sy = py[b] - py[a]
        sxy = pxy[b] - pxy[a]
        sy2 = py2[b] - py2[a]
        den = n * sx2 - sx * sx
        if den <= 1e-12:
            return max(0.0, sy2 - sy * sy / n), 0.0, sy / n
        slope = (n * sxy - sx * sy) / den
        inter = (sy - slope * sx) / n
        rss = max(0.0, sy2 - sy * sy / n -
                  (n * sxy - sx * sy) ** 2 / (n * den))
        return rss, slope, inter

    best = None
    for b in range(6, m - 6):
        r1, _, _ = lin(0, b)
        r2, _, _ = lin(b, m)
        r = r1 + r2
        if best is None or r < best[1]:
            best = (b, r)
    b = best[0]
    _, sl1, ic1 = lin(0, b)
    _, sl2, ic2 = lin(b, m)
    x = tt[b]
    jump = (ic2 + sl2 * x) - (ic1 + sl1 * x)
    return b, jump, sl1, sl2


def _percentile(xs, q):
    if not xs:
        return 0.0
    ys = sorted(xs)
    i = q * (len(ys) - 1)
    lo = int(i)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (ys[hi] - ys[lo]) * (i - lo)


def _window_score(tc, s, k, half_days, min_n=5, max_extend=30.0):
    """Median of the smoothed log values in the next half_days minus
    the median of the previous half_days (index k excluded).  Each
    side uses all readings within half_days, or the nearest min_n
    readings (up to max_extend days away) when fewer are available,
    so a long inactive gap cannot let one side reach across it.
    Returns None when a side stays empty.  Boundaries are found with
    bisect, not by scanning, so this stays fast on 30000 points."""
    t0 = tc[k]
    n = len(tc)
    lo = bisect.bisect_left(tc, t0 - half_days, 0, k)
    if k - lo < min_n:
        lo = max(bisect.bisect_left(tc, t0 - max_extend, 0, k), k - min_n)
    if k - lo <= 0:
        return None
    hi = bisect.bisect_right(tc, t0 + half_days, k + 1, n)
    if hi - (k + 1) < min_n:
        hi = min(bisect.bisect_right(tc, t0 + max_extend, k + 1, n),
                 k + 1 + min_n)
    if hi - (k + 1) <= 0:
        return None
    return _med_slice(s, k + 1, hi) - _med_slice(s, lo, k)


def _record_onset(tc, s, anchor):
    """Onset of a continuing rise: the first reading whose smoothed log
    level exceeds the 90th percentile of the first-quarter level by
    0.05, and is still above it 10 days later (a transient fails the
    persistence check).  Immune to the operating-level alternation
    because the threshold sits above the early level range.  Returns
    None when the level never leaves the early range."""
    m = len(s)
    q = max(5, m // 4)
    thr = _percentile(s[:q], 0.90) + 0.05
    for k in range(m):
        if s[k] <= thr:
            continue
        j = k
        while j < m and tc[j] < tc[k] + 10.0:
            j += 1
        if j < m and s[j] > thr:
            return k
        if j >= m and s[-1] > thr:
            return k
    return None


def _walkback_onset(tc, s, anchor, sc=None):
    """Walk back from the anchor while the 3-day level score stays
    above 40% of its maximum: the change's leading edge.  The
    long-window anchor can sit days into the change; the walk-back
    recovers where the level first started moving."""
    m = len(s)
    if sc is None:
        sc = [_window_score(tc, s, k, 3.0) for k in range(m)]
    mx = max((x for x in sc if x is not None), default=0.0)
    k = anchor
    while k > 0:
        x = sc[k - 1]
        if x is None or x <= 0.4 * mx:
            break
        k -= 1
    return k


def local_scores(s, w=10):
    """score[k] = median(s[k:k+w]) - median(s[k-w:k]); None near edges."""
    m = len(s)
    out = [None] * m
    for k in range(w, m - w):
        out[k] = median(s[k:k + w]) - median(s[k - w:k])
    return out


def lin_slope(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _idx_range(tc, center_t, days):
    """Indices with time within [center_t-days, center_t+days]."""
    lo = 0
    hi = len(tc) - 1
    for i, tt in enumerate(tc):
        if tt < center_t - days:
            lo = i
        if tt <= center_t + days:
            hi = i
    return lo, hi


def _level_window(tc, s, k, half_days=14.0, min_n=5, max_extend=30.0):
    """(pre, post) medians of the smoothed log values in the previous
    / next half_days around index k (k excluded), each side extended
    to the nearest min_n readings (up to max_extend days) when fewer
    are available.  Time-based, so it means the same thing on a
    sparse series and on one with 8 readings a day."""
    t0 = tc[k]
    n = len(tc)
    lo = bisect.bisect_left(tc, t0 - half_days, 0, k)
    if k - lo < min_n:
        lo = max(bisect.bisect_left(tc, t0 - max_extend, 0, k), k - min_n)
    hi = bisect.bisect_right(tc, t0 + half_days, k + 1, n)
    if hi - (k + 1) < min_n:
        hi = min(bisect.bisect_right(tc, t0 + max_extend, k + 1, n),
                 k + 1 + min_n)
    pre = _med_slice(s, lo, k) if k - lo > 0 else None
    post = _med_slice(s, k + 1, hi) if hi - (k + 1) > 0 else None
    return pre, post


def _midpoint_onset(tc, s, yc, b):
    """First sustained crossing of a point 60% of the way (in log)
    from the local pre level to the local post level around b.
    Good for steps and spikes (post level is a plateau or returns);
    too late for a continuing rise."""
    m = len(s)
    pre, post = _level_window(tc, s, b)
    if pre is None or post is None:
        return b
    mid = pre + 0.6 * (post - pre)
    lo, hi = _idx_range(tc, tc[b], 15.0)
    for i in range(lo, hi + 1):
        # median of the RAW (glitch-cleaned) log values in the next 2
        # days (time-based, so a long inactive gap cannot pull post-gap
        # readings into the check for a pre-gap reading, and the
        # smoothing cannot smear a spike backwards into pre-spike
        # readings)
        j = i
        vals = []
        while j < m and tc[j] <= tc[i] + 2.0:
            vals.append(yc[j])
            j += 1
        if vals and median(vals) > mid:
            return i
    return b


def _slope_onset(tc, s, anchor):
    """Onset of a continuing rise: the first index where the forward
    local slope of the smoothed log series clearly exceeds the drift
    slope seen in the first quarter, and stays up (a restart transient
    fails the persistence check).
    """
    m = len(s)
    w = 12
    slopes = [None] * m
    for k in range(0, m - w):
        slopes[k] = lin_slope(tc[k:k + w], s[k:k + w])
    pre = [x for x in slopes[:max(1, m // 4)] if x is not None]
    d0 = median(pre) if pre else 0.0
    noise = mad(pre) if pre else 0.0
    thr = max(0.03, d0 + 2.0 * noise)
    base = median(s[:max(1, m // 4)])
    for k in range(0, m - w):
        if slopes[k] is None or slopes[k] <= thr:
            continue
        if s[k] <= base + 0.05:
            continue
        # persistence: slope still up 3 readings later, level still up
        # 6 readings later (a transient decays instead)
        if k + 3 < m and (slopes[k + 3] is None or slopes[k + 3] <= thr):
            continue
        if k + 6 < m and s[k + 6] <= base + 0.10:
            continue
        return k
    return None


def _classify(tc, yc, s, onset_idx):
    """Label from the post-onset shape. Returns (label, pre_level)."""
    m = len(s)
    on_t = tc[onset_idx]
    # pre level: smoothed values in the 14 days before the onset
    # (at least 5 readings), so it means the same on a sparse series
    # and on one with 8 readings a day
    lo = bisect.bisect_left(tc, on_t - 14.0, 0, onset_idx)
    if onset_idx - lo < 5:
        lo = max(0, onset_idx - 5)
    pre = s[lo:onset_idx] or s[:onset_idx]
    base_pre = median(pre) if pre else s[0]
    pre_level = math.exp(base_pre)
    post = [math.exp(x) for x in yc[onset_idx:]]
    if not post:
        return "no_change", pre_level
    peak = max(post)
    tail_n = min(10, len(post))
    tail_level = median(post[-tail_n:])
    half = len(post) // 2
    late_slope = lin_slope(tc[onset_idx + half:], yc[onset_idx + half:]) \
        if len(post) - half >= 3 else 0.0
    mid_late = median(post[half:]) if half < len(post) else tail_level
    # spike: the peak towers over BOTH the tail (it recovered) and the
    # baseline. A step's overshoot is far smaller than its plateau.
    if (peak > 1.5 * tail_level and peak > 1.4 * pre_level) or \
            (peak > 1.4 * pre_level and tail_level < 1.15 * pre_level):
        return "spike_recovery", pre_level
    if tail_level > 1.10 * pre_level:
        # rise vs step: does the tail sit far above the level just after
        # the onset (a rise keeps climbing) or about the same (a plateau)?
        # Early post level: raw values in the first 14 days after the
        # onset, skipping the first 2 readings (the transition itself).
        hi = bisect.bisect_right(tc, on_t + 14.0, onset_idx + 1, m)
        ep = post[2:hi - onset_idx] if hi - onset_idx > 2 else post[2:]
        early_post = median(ep) if ep else median(post)
        if tail_level > 1.3 * early_post or late_slope > 0.02:
            return "sustained_rise", pre_level
        return "step_stable", pre_level
    if peak > 1.4 * pre_level:
        return "spike_recovery", pre_level
    return "no_change", pre_level



def _rule_c_tail(tc, yc, ta):
    """True when the series ends in a clear upward departure of 2-5
    elevated active readings (rule C): too recent to confirm.

    tc/yc are the glitch-cleaned active readings; ta the full active
    timestamps. Returns (fires, first_elevated_idx, last_normal_time).
    """
    n = len(tc)
    if n < 15:
        return False, None, None
    base = median(yc[:max(1, int(n * 0.8))])
    last_normal = -1
    for i in range(n):
        if yc[i] <= base + 0.05:
            last_normal = i
    tail = list(range(last_normal + 1, n))
    if not tail:
        return False, None, None
    elev = [i for i in tail if yc[i] > base + 0.13]
    if not 2 <= len(elev) <= 5:
        return False, None, None
    if yc[-1] <= base + 0.05:
        return False, None, None
    # the departure must be clear: the median of the whole tail (not
    # just the elevated subset) sits well above the baseline, so a
    # noisy ending with a couple of high readings does not trigger it
    if median([yc[i] for i in tail]) <= base + 0.20:
        return False, None, None
    pre_times = [tt for tt in ta if tt < tc[elev[0]]]
    if not pre_times:
        return False, None, None
    mid = 0.5 * (pre_times[-1] + tc[elev[0]])
    if ta[-1] - mid >= 7.0:
        return False, None, None
    # not a return to an earlier high regime
    early = median(yc[:max(1, n // 4)])
    tail_level = median([yc[i] for i in elev])
    if abs(tail_level - early) < 0.10:
        return False, None, None
    return True, elev[0], tc[last_normal]


def solve(t, v):
    # ---- 1. floor / active split -------------------------------------
    if v:
        sv = sorted(v)
        med0 = median(sv)
        p10 = sv[max(0, int(0.1 * len(sv)))]
        p90 = sv[min(len(sv) - 1, int(0.9 * len(sv)))]
        if med0 <= 0.2 and p90 / max(p10, 1e-12) > 3.0:
            # every reading looks like a low, widely spread floor value
            return "insufficient_data", None
    thr = floor_threshold(v)
    act = [(tt, vv) for tt, vv in zip(t, v) if thr is None or vv > thr]
    if not act:
        return "insufficient_data", None
    ta = [a[0] for a in act]
    va = [a[1] for a in act]

    # ---- 2. rules A and B (full active set, glitches included) --------
    if len(act) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- 3. glitches + smoothing --------------------------------------
    y = [math.log(x) for x in va]
    tc, yc = remove_glitches(ta, y)
    if len(tc) < 15:
        tc, yc = ta, y
    s = smooth(tc, yc)
    m = len(s)

    # ---- 4. change location and magnitude ------------------------------
    # Time-aware local scores: the median of the smoothed log values in
    # the next half_days minus the median of the previous half_days.
    # Each side extends (up to 30 days) until it holds 5 readings, so
    # a long inactive gap cannot let one side reach across it and pull
    # the anchor to the pre-gap side. sc: 3-day half-window (sharp
    # changes); ls: 7-day half-window.
    b, jump, _sl1, _sl2 = two_line_scan(tc, s)
    sc = [_window_score(tc, s, k, 3.0) for k in range(m)]
    ls = [_window_score(tc, s, k, 7.0) for k in range(m)]
    max_local = max((x for x in sc if x is not None), default=0.0)
    max_ls = max((x for x in ls if x is not None), default=0.0)
    total = median(s[-max(1, m // 4):]) - median(s[:max(1, m // 4)])
    # A noise burst can push one local score up, but a real change
    # also shifts the end level (or is very large); require both.
    # The total is measured quarter-to-quarter so a restart transient
    # or a single high operating-level block cannot inflate it.
    changed = ((max_local >= 0.12 and total >= 0.10) or max_local >= 0.35
               or (jump >= 0.25 and total >= 0.10) or jump >= 0.5
               or total >= 0.5 or max_ls >= 0.40)
    if not changed:
        # rule C can still apply when no change is confirmed
        fires, _, _ = _rule_c_tail(tc, yc, ta)
        if fires:
            return "insufficient_data", None
        return "no_change", None

    # ---- 5. anchor and onset -------------------------------------------
    # Anchor: the first index whose long-window level score reaches
    # 80% of its maximum. The search is restricted to the middle 80%
    # of the series so a restart transient at the start or a burst at
    # the end cannot pull it away. Fall back to the short window,
    # then the two-line break, when the long-window signal is weak.
    kL = b
    lo_a, hi_a = int(0.10 * m), int(0.90 * m)
    mid_ls = [x for x in ls[lo_a:hi_a] if x is not None]
    max_ls_mid = max(mid_ls) if mid_ls else 0.0
    if max_ls_mid >= 0.10:
        for k in range(lo_a, hi_a):
            if ls[k] is not None and ls[k] >= 0.8 * max_ls_mid:
                kL = k
                break
    elif max_local >= 0.10:
        for k in range(lo_a, hi_a):
            if sc[k] is not None and sc[k] >= 0.8 * max_local:
                kL = k
                break

    m_on = _midpoint_onset(tc, s, yc, kL)
    label, pre_level = _classify(tc, yc, s, m_on)
    onset_idx = m_on
    if label == "sustained_rise":
        # No single estimator is reliable for every rise shape: the
        # walk-back is fooled by a late anchor, the slope onset by a
        # plateau between stages, the record onset by a drifting
        # operating level. The median of the three is robust as long
        # as at most one of them is far off. When the slope onset is
        # far from BOTH the others (a plateau between stages makes
        # it land in the second stage), drop it and average the rest.
        wb = _walkback_onset(tc, s, kL, sc)
        sl = _slope_onset(tc, s, m_on)
        rc = _record_onset(tc, s, m_on)
        cands = [wb, sl, rc]
        # Drop the slope onset only when the other two agree with each
        # other but not with it (a plateau between stages lands it in
        # the second stage). When the walk-back and the record disagree
        # too, there is no consensus to trust, so keep all three and
        # let the median decide.
        if sl is not None and rc is not None and \
                abs(tc[wb] - tc[rc]) <= 10.0 and \
                abs(tc[sl] - tc[wb]) > 10.0 and abs(tc[sl] - tc[rc]) > 10.0:
            cands = [wb, rc]
        cands = [c for c in cands if c is not None]
        if cands:
            onset_idx = int(median(cands))
            label2, _ = _classify(tc, yc, s, onset_idx)
            if label2 != "no_change":
                label = label2
    onset = tc[onset_idx]

    # ---- 6. rule C: the detected change may itself be only the tail ----
    fires, elev0, last_normal_t = _rule_c_tail(tc, yc, ta)
    if fires and onset >= last_normal_t:
        return "insufficient_data", None

    if label == "no_change":
        return "no_change", None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = solve(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
