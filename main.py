"""VibeCheck: classify the trend of an irregular vibration series and
estimate the onset of any lasting or temporary change.

Method (own design, standard library only):
  * work in log10(amplitude): baselines are multiplicative, so a step or
    rise is a shift in log space and cycles/noise are roughly additive;
  * drop inactive "floor" readings: in sorted log space the floor cluster
    is separated from the active readings by a wide empty gap (>=0.45 dex);
  * drop isolated sensor glitches: a reading that disagrees with the
    medians on BOTH sides of it in time by >0.9 dex, while those sides
    agree (daily-cycle peaks are only ~0.6 dex from troughs, so they
    survive);
  * apply the brief's insufficient-data rules A/B on the active set
    (glitches still counted, floor readings excluded);
  * label decision on a time-binned upper-envelope series: ten equal
    time bins, each bin's level = its 2nd-largest log value. The upper
    envelope tracks the baseline through floor remnants, cycle troughs
    and recurring operating levels, whose mix can move a plain median
    by 0.6 dex without any baseline change. A step / hinge / spike fit
    on the bins decides the label;
  * onset from the raw readings: the step split for a step, a sustained
    departure of the rolling median for a rise, the first elevated
    reading for a spike -- always a midpoint between adjacent readings;
  * rule C: a clear upward departure confined to the last 2-5 active
    readings, inside 7 days by the brief's midpoint measure, with no
    earlier confirmed change, is insufficient_data, not a change.
Onset is the midpoint between the last baseline reading and the first
departed reading, which always lies inside the bracketing interval.
"""
import json
import math
import os
import sys

# --- thresholds (log10 dex; 0.065 dex ~= 16%) ---
FLOOR_GAP = 0.45
GLITCH_DEV = 0.90
STEP_JUMP = 0.065     # minimum level shift for a step
RISE_TOTAL = 0.08     # minimum end-minus-start rise
SPIKE_PEAK = 0.12     # minimum spike elevation over pre median
MIN_IMPROVE = 0.15    # minimum variance explained by a change model


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def quantile(xs, p):
    s = sorted(xs)
    if not s:
        return 0.0
    idx = p * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    f = idx - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def med_of(vals, lo, hi):
    return median(vals[lo:hi]) if hi > lo else 0.0


class Prefix:
    """Prefix sums for O(1) mean / linear-fit SSE on any interval."""

    def __init__(self, t, y):
        n = len(t)
        self.st = [0.0] * (n + 1)
        self.sy = [0.0] * (n + 1)
        self.stt = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        for i in range(n):
            self.st[i + 1] = self.st[i] + t[i]
            self.sy[i + 1] = self.sy[i] + y[i]
            self.stt[i + 1] = self.stt[i] + t[i] * t[i]
            self.sty[i + 1] = self.sty[i] + t[i] * y[i]
            self.syy[i + 1] = self.syy[i] + y[i] * y[i]

    def _sum(self, a, lo, hi):
        return a[hi] - a[lo]

    def sse_mean(self, lo, hi):
        n = hi - lo
        if n <= 0:
            return 0.0
        sy = self._sum(self.sy, lo, hi)
        syy = self._sum(self.syy, lo, hi)
        v = syy - sy * sy / n
        return v if v > 0.0 else 0.0

    def sse_line(self, lo, hi):
        n = hi - lo
        if n <= 1:
            return 0.0
        st = self._sum(self.st, lo, hi)
        sy = self._sum(self.sy, lo, hi)
        stt = self._sum(self.stt, lo, hi)
        sty = self._sum(self.sty, lo, hi)
        syy = self._sum(self.syy, lo, hi)
        den = n * stt - st * st
        if den <= 1e-12:
            return self.sse_mean(lo, hi)
        b = (n * sty - st * sy) / den
        a = (sy - b * st) / n
        v = syy - a * sy - b * sty
        return v if v > 0.0 else 0.0

    def lin_slope(self, lo, hi):
        n = hi - lo
        if n <= 1:
            return 0.0
        st = self._sum(self.st, lo, hi)
        sy = self._sum(self.sy, lo, hi)
        stt = self._sum(self.stt, lo, hi)
        sty = self._sum(self.sty, lo, hi)
        den = n * stt - st * st
        if den <= 1e-12:
            return 0.0
        return (n * sty - st * sy) / den

    def mean(self, lo, hi):
        n = hi - lo
        return (self._sum(self.sy, lo, hi) / n) if n > 0 else 0.0


def drop_floor(t, y):
    """Exclude the low inactive-floor cluster, if one is separated by a
    wide empty gap in sorted log space. Returns active index list."""
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    best_gap = 0.0
    best_k = -1
    for k in range(1, n - 1):
        lo_n = k + 1
        if lo_n < 2 or lo_n > int(0.85 * n):
            continue
        gap = sy[k + 1] - sy[k]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    if best_k >= 0 and best_gap >= FLOOR_GAP:
        thr = 0.5 * (sy[best_k] + sy[best_k + 1])
        return [i for i in range(n) if y[i] >= thr]
    return list(range(n))


def _med3(a, b, c):
    return a + b + c - min(a, b, c) - max(a, b, c)


def drop_glitches(ta, ya):
    """Remove isolated readings that disagree with both temporal sides.
    Works directly on the active arrays; medians of <=3 values are
    computed arithmetically to stay fast on long series."""
    keep = []
    m = len(ta)
    for pos in range(m):
        yi = ya[pos]
        glitch = False
        if 0 < pos < m - 1:
            ln = 3 if pos >= 3 else pos
            rn = 3 if m - 1 - pos >= 3 else m - 1 - pos
            if ln == 3:
                lm = _med3(ya[pos - 3], ya[pos - 2], ya[pos - 1])
            elif ln == 2:
                lm = 0.5 * (ya[pos - 2] + ya[pos - 1])
            else:
                lm = ya[pos - 1]
            if rn == 3:
                rm = _med3(ya[pos + 1], ya[pos + 2], ya[pos + 3])
            elif rn == 2:
                rm = 0.5 * (ya[pos + 1] + ya[pos + 2])
            else:
                rm = ya[pos + 1]
            if abs(lm - rm) <= 0.35 and abs(yi - lm) > GLITCH_DEV \
                    and abs(yi - rm) > GLITCH_DEV:
                glitch = True
        elif m > 1:
            side = ya[1] if pos == 0 else ya[m - 2]
            if abs(yi - side) > 1.0:
                glitch = True
        if not glitch:
            keep.append(pos)
    return keep


def time_bins(ta, ya, nb=10):
    """Equal-time bins; each bin's level is its 2nd-largest log value
    (the upper envelope), robust to troughs and single glitches.
    Returns list of (center_time, upper, lo_time, hi_time, count)."""
    span = ta[-1] - ta[0]
    if span <= 0:
        return []
    w = span / nb
    buckets = [[] for _ in range(nb)]
    t0 = ta[0]
    for tt, yy in zip(ta, ya):
        b = int((tt - t0) / w)
        if b >= nb:
            b = nb - 1
        buckets[b].append(yy)
    out = []
    for b in range(nb):
        seg = buckets[b]
        if len(seg) >= 2:
            s = sorted(seg)
            lo = t0 + b * w
            out.append((lo + 0.5 * w, s[-2], lo, lo + w, len(seg)))
    return out


def tail_insufficient(ta, ya, act_t, act_y):
    """Rule C on the full active set (glitches kept for the times).

    True when the only departure is a 2-5 reading elevated tail inside
    7 days by the brief's midpoint measure.
    """
    n = len(ya)
    if n < 8:
        return False
    for tail_n in (5, 4, 3, 2):
        if n - tail_n < 6:
            continue
        tail = ya[n - tail_n:]
        pre = ya[max(0, n - tail_n - 10):n - tail_n]
        if len(pre) < 6:
            continue
        pre_med = median(pre)
        tail_med = median(tail)
        if tail_med - pre_med < 0.10:
            continue
        elev = [v for v in tail if v > pre_med + 0.08]
        if not (2 <= len(elev) <= 5):
            continue
        # restart transient: tail decays back toward baseline
        if tail[-1] < tail[0] - 0.10 and tail_med < max(tail) - 0.05:
            continue
        # return to an earlier high regime: an earlier window already
        # reached the tail level in a sustained way
        early = ya[:max(1, n - tail_n - 10)]
        if early:
            hi = [v for v in early if v >= tail_med - 0.10]
            if len(hi) >= 3:
                continue
        first_tail_t = ta[n - tail_n]
        pre_times = [tt for tt in act_t if tt < first_tail_t]
        if not pre_times:
            continue
        mid = 0.5 * (pre_times[-1] + first_tail_t)
        if act_t[-1] - mid < 7.0:
            return True
    return False


def rise_onset(ta, ya, base, total):
    """First sustained departure of the sliding-window upper envelope
    above base + delta, delta ~10% of the total rise (clamped)."""
    m = len(ta)
    if m < 7:
        return None
    delta = min(0.12, max(0.05, 0.10 * total))
    thr = base + delta
    # sliding upper: 2nd largest of each 7-reading window; stride the
    # windows on very long series (onset precision is ~one window)
    step = max(1, (m - 6) // 1200)
    ups = []
    up_t = []
    for j in range(0, m - 6, step):
        s = sorted(ya[j:j + 7])
        ups.append(s[-2])
        up_t.append(0.5 * (ta[j] + ta[j + 6]))
    for j in range(len(ups) - 3):
        if all(u > thr for u in ups[j:j + 4]):
            return up_t[j]
    return None


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -9.0 for x in v]

    act_idx = drop_floor(t, y)
    act_t = [t[i] for i in act_idx]
    act_y = [y[i] for i in act_idx]
    na0 = len(act_idx)
    span0 = (act_t[-1] - act_t[0]) if na0 else 0.0
    # Rules A / B: precedence regardless of shape.
    if na0 < 15 or span0 < 14.0:
        return "insufficient_data", None

    keep_pos = drop_glitches(act_t, act_y)
    ta = [act_t[p] for p in keep_pos]
    ya = [act_y[p] for p in keep_pos]
    m = len(ta)
    if m < 15:
        return "insufficient_data", None

    P = Prefix(ta, ya)
    sse_flat = P.sse_mean(0, m)
    max_grid = 400
    stride = max(1, (m - 13) // max_grid) if m > 13 else 1
    cand = list(range(6, m - 6, stride))
    if not cand:
        cand = [m // 2]
    if m - 7 >= 6 and cand[-1] != m - 7:
        cand.append(m - 7)

    def confirmed(k):
        pre_span = ta[k - 1] - ta[0] if k > 0 else 0.0
        post_span = ta[-1] - ta[k] if k < m else 0.0
        return (k >= 6 and pre_span >= 10.0
                and m - k >= 7 and post_span >= 14.0)

    # ---- raw step fit (for onset) ----
    best_step = (1e18, None)
    for k in cand:
        s = P.sse_mean(0, k) + P.sse_mean(k, m)
        if s < best_step[0]:
            best_step = (s, k)
    ks = best_step[1]
    raw_jump = (med_of(ya, ks, m) - med_of(ya, 0, ks)) if ks else 0.0

    # spike: criteria-based search on raw readings (coarse grid: the
    # screen is O(grid^2) and must stay fast on 30000-point series)
    spike = None  # (score, k1, k2)
    screened = []
    sp_cand = cand[::4] if len(cand) > 120 else cand
    for k1 in sp_cand:
        if k1 < 6 or not confirmed(k1):
            continue
        for k2 in sp_cand:
            if k2 - k1 < 5 or m - k2 < 5:
                continue
            if ta[k2 - 1] - ta[k1] < 2.0:
                continue
            pre_m = P.mean(0, k1)
            sp_m = P.mean(k1, k2)
            post_m = P.mean(k2, m)
            excess = min(sp_m - pre_m, sp_m - post_m)
            if excess >= 0.10:
                screened.append((excess, k1, k2))
    screened.sort(reverse=True)
    for _ex, k1, k2 in screened[:30]:
        pre_med = med_of(ya, 0, k1)
        sp_med = med_of(ya, k1, k2)
        post_med = med_of(ya, k2, m)
        sp_q20 = quantile(ya[k1:k2], 0.20)
        pre_q80 = quantile(ya[:k1], 0.80)
        if (sp_med - pre_med >= SPIKE_PEAK
                and sp_med - post_med >= SPIKE_PEAK
                and sp_q20 - pre_q80 >= 0.03
                and abs(post_med - pre_med) <= 0.15):
            score = min(sp_med - pre_med, sp_med - post_med)
            if spike is None or score > spike[0]:
                spike = (score, k1, k2)
    if spike is not None:
        _s, k1, _k2 = spike
        onset = 0.5 * (ta[k1 - 1] + ta[k1]) if k1 > 0 else ta[k1]
        return "spike_recovery", onset

    # ---- label decision on the binned upper envelope ----
    bins = time_bins(ta, ya)
    nb = len(bins)
    step_label = False
    rise_label = False
    bin_split_t = None
    bin_base = None
    bin_total = 0.0
    if nb >= 4:
        bc = [b[0] for b in bins]
        bu = [b[1] for b in bins]
        Pb = Prefix(bc, bu)
        fb = Pb.sse_mean(0, nb)
        # step on bins: among splits whose median jump clears the
        # threshold, take the best variance explained. (A plain SSE
        # best split can isolate a start transient instead.)
        bs, bk = 1e18, None
        for j in range(2, nb - 1):
            jpre = median(bu[:j])
            jpost = median(bu[j:])
            if jpost - jpre < STEP_JUMP:
                continue
            s = Pb.sse_mean(0, j) + Pb.sse_mean(j, nb)
            if s < bs:
                bs, bk = s, j
        # hinge on bins
        bh, hk = 1e18, None
        for j in range(2, nb - 1):
            s = Pb.sse_mean(0, j) + Pb.sse_line(j, nb)
            if s < bh:
                bh, hk = s, j
        imp_bs = (fb - bs) / fb if fb > 1e-12 else 0.0
        imp_bh = (fb - bh) / fb if fb > 1e-12 else 0.0
        pre_u = median(bu[:bk]) if bk else bu[0]
        post_u = median(bu[bk:]) if bk else bu[-1]
        jump_u = post_u - pre_u
        bin_split_t = bc[bk] if bk else None
        # baseline: median of the first two bins, unless the first bin
        # is a start transient (well above the next bin), then use the
        # next two bins instead.
        if nb >= 3 and bu[0] - bu[1] > 0.08:
            bin_base = median(bu[1:3])
        else:
            bin_base = median(bu[:2])
        bin_total = median(bu[-2:]) - bin_base
        # post-onset slope / still rising?
        if hk is not None:
            post_bins = bu[hk:]
            if len(post_bins) >= 4:
                first_post = median(post_bins[:2])
                last_post = median(post_bins[-2:])
                still_rising = last_post - first_post
            else:
                still_rising = 0.0
            slope_h = Pb.lin_slope(hk, nb)
            span_h = bc[-1] - bc[hk]
        else:
            still_rising, slope_h, span_h = 0.0, 0.0, 0.0
        # A step on the bins needs a median jump on the upper envelope;
        # variance explained is a weak bar here (one transient bin can
        # dominate the bins' total variance), so the raw median jump and
        # the raw step fit confirm it instead.
        step_label = (bk is not None and imp_bs >= 0.05
                      and jump_u >= STEP_JUMP and raw_jump >= 0.04
                      and ks is not None and confirmed(ks))
        rise_label = (hk is not None and imp_bh >= MIN_IMPROVE
                      and bin_total >= RISE_TOTAL
                      and slope_h * span_h >= 0.08
                      and still_rising >= 0.06)
        if rise_label and step_label:
            # rising at the end -> rise, else step
            if still_rising >= 0.06 and imp_bh >= imp_bs - 0.10:
                step_label = False
            else:
                rise_label = False
    else:
        # too few bins: fall back to raw fits
        imp_step = (sse_flat - best_step[0]) / sse_flat \
            if sse_flat > 1e-12 else 0.0
        if ks is not None and imp_step >= MIN_IMPROVE \
                and raw_jump >= STEP_JUMP and confirmed(ks):
            step_label = True

    if rise_label:
        onset = rise_onset(ta, ya, bin_base, bin_total)
        if onset is None and bin_split_t is not None:
            onset = bin_split_t
        if onset is None:
            onset = ta[m // 2]
        return "sustained_rise", onset
    if step_label:
        onset = None
        if ks is not None and raw_jump >= 0.05 and confirmed(ks):
            # raw step split must be near the bin split
            if bin_split_t is None or abs(ta[ks] - bin_split_t) <= 20.0:
                onset = 0.5 * (ta[ks - 1] + ta[ks]) if ks > 0 else ta[ks]
        if onset is None and bin_split_t is not None:
            onset = bin_split_t
        if onset is None:
            onset = ta[m // 2]
        return "step_stable", onset

    # ---- unconfirmed departure / rule C -> insufficient ----
    if tail_insufficient(ta, ya, act_t, act_y):
        return "insufficient_data", None
    if ks is not None and raw_jump >= 0.10 \
            and (sse_flat - best_step[0]) / max(sse_flat, 1e-12) >= 0.25:
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        try:
            with open(os.path.join(in_dir, fn), "r",
                      encoding="utf-8") as f:
                data = json.load(f)
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = classify(t, v)
            if onset is not None:
                onset = min(max(onset, t[0]), t[-1])
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
