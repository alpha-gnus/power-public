"""Feasible-schedule bound on the one-cycle TB8 proxy.

TB8 takes the day's 8 cheapest and 8 dearest hours wherever they fall. A battery can't: it holds
at most 8 units, can only discharge what it has charged, and cycles once a day. This re-runs the
same prices under exactly those constraints, solved exactly by dynamic programming, so the gap to
the unordered proxy is what the proxy overstates by ignoring feasibility.

Model (one unit = one hour at full power): hours h = 1..H (23/24/25 on clock-change days), price
p_h, stock s in 0..8. One action per hour: charge (cost p_h / 0.85), discharge (revenue p_h) or
idle; discharge only if s >= 1, charge only if s <= 7. Value = (revenue - cost) / 8, on the same
EUR/MWh scale as the unordered proxy (mean top 8 - mean bottom 8 / 0.85) and the block rules.

feasible_within_day   s = 0 at the first hour, exactly 8 charges and 8 discharges (so s ends at
                      0), DP over (s, charges, discharges), floored at 0 (no cycle is allowed).
                      Charges and discharges can interleave, only s >= 0 is required.

feasible_carryover    same DP run continuously over the window per zone, s carried across
                      midnight, each day a full cycle or none. Every day nets to zero, so s is 0
                      at every midnight and the window optimum equals the sum of the within-day
                      optima. The DP is run anyway and M-3 checks the identity.

feasible_carry_cap    sensitivity: at most 8 charges and 8 discharges per day, s carried across
                      midnight, s = 0 at both ends of the window, so an evening charge can be
                      sold the next morning.

overstatement = 1 - sum(feasible) / sum(unordered) over the window, per zone.

The contiguous-block rules at the bottom (ordered_within_day, ordered_carryover,
ordered_carry_next) are sensitivities: they measure the cost of contiguity, not of feasibility.

Deterministic re-dispatch of published hourly prices, no estimation.
"""
import numpy as np
import pandas as pd

import _bootstrap as bs

PROXY_ZONES = ('SUD', 'SICI', 'SARD', 'NORD')
K = bs.TB_K
NEG = -np.inf
CHAIN_RULES = ('order', 'cap')
N_MILP_DAYS = 20            # seeded random zone-days checked against the 0/1 programme
MILP_OPTIONS = {'mip_rel_gap': 0.0}   # HiGHS default is 1e-4, the reference has to be exact
WINDOW_CSV = 'p2_proxy_window.csv'


# ------------------------------------------------------------ the DP kernel
def _fresh(k: int = K) -> np.ndarray:
    """V[s, nc, nd]: best value so far with stock s, nc charges and nd discharges used today.
    -inf = unreachable.
    """
    return np.full((k + 1, k + 1, k + 1), NEG)


def _step(V: np.ndarray, price: float, eta: float) -> np.ndarray:
    """One hour of the state machine. Array bounds keep s in [0, k], nc <= k, nd <= k; the -inf cells
    handle reachability (no discharge from s = 0, no charge from s = k).
    """
    new = V.copy()                                                                   # idle
    np.maximum(new[1:, 1:, :], V[:-1, :-1, :] - price / eta, out=new[1:, 1:, :])   # charge
    np.maximum(new[:-1, :, 1:], V[1:, :, :-1] + price, out=new[:-1, :, 1:])        # discharge
    return new


def _run_hours(V: np.ndarray, prices, eta: float) -> np.ndarray:
    for p in prices:
        V = _step(V, float(p), eta)
    return V


def unordered_C(p_day, eta: float = bs.ETA_RT, k: int = K) -> float:
    """TB8 proxy (convention C) on the day's hours, floored. Same as zone_day.conv_C."""
    p = np.sort(np.asarray(p_day, dtype=float))
    if p.size < 2 * k:
        return float('nan')
    return max(0.0, float(p[-k:].mean() - p[:k].mean() / eta))


def feasible_within_day(p_day, eta: float = bs.ETA_RT, k: int = K, raw: bool = False) -> float:
    """Exact one-cycle optimum inside the day (see the module docstring)."""
    p = np.asarray(p_day, dtype=float)
    if p.size < 2 * k:
        return float('nan')
    V = _fresh(k)
    V[0, 0, 0] = 0.0
    V = _run_hours(V, p, eta)
    v = float(V[0, k, k]) / k                 # s is 0 whenever nc == nd
    return v if raw else max(0.0, v)


def feasible_chain(days, rule: str, eta: float = bs.ETA_RT, k: int = K) -> dict:
    """DP run continuously over consecutive days of one zone.
      rule 'order': at each midnight only (nc, nd) in {(0, 0), (k, k)} survives, a full cycle or none
      rule 'cap':   every (nc, nd) with nc <= k, nd <= k survives (throughput-cap sensitivity)
    In both, today's counts reset to (0, 0) and s carries. Starts and ends with s = 0.
    """
    assert rule in CHAIN_RULES, rule
    V = _fresh(k)
    V[0, 0, 0] = 0.0
    prev = None
    n_midnight_with_stock = 0          # interior midnights where some s >= 1 is reachable
    last = len(days) - 1               # (reachable, not necessarily used by the optimum)
    for i, (d, p) in enumerate(days):
        if prev is not None:
            assert (pd.Timestamp(d) - pd.Timestamp(prev)).days == 1, (prev, d, 'not consecutive')
        prev = d
        V = _run_hours(V, p, eta)
        nv = _fresh(k)
        if rule == 'order':
            nv[:, 0, 0] = np.maximum(V[:, 0, 0], V[:, k, k])
        else:
            nv[:, 0, 0] = V.max(axis=(1, 2))
        if i < last:
            n_midnight_with_stock += int(np.isfinite(nv[1:, 0, 0]).any())
        V = nv
    by_stock = V[:, 0, 0]                                  # value by terminal stock
    return {'total': float(by_stock[0]) / k,               # s = 0 at the window's end
            'best_any_terminal': float(by_stock.max()) / k,
            'argmax_terminal_stock': int(np.argmax(by_stock)),
            'n_terminal_finite': int(np.isfinite(by_stock).sum()),   # 1 => only s = 0 reachable
            'n_midnight_with_stock': n_midnight_with_stock,
            'n_days': len(days)}


# --------------------------------------------------- exact references (tests, M-2)
def milp_within_day(p_day, eta: float = bs.ETA_RT, k: int = K) -> float:
    """Exact reference: the same problem as a 0/1 programme (scipy milp, HiGHS).
    c_h, d_h in {0,1}; sum c = sum d = k; one action per hour; prefix stock
    sum_{i<=h}(c_i - d_i) >= 0 (<= k follows from sum c = k).
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    p = np.asarray(p_day, dtype=float)
    H = p.size
    cost = np.concatenate([p / eta, -p])                   # minimise cost - revenue
    A_eq = np.zeros((2, 2 * H))
    A_eq[0, :H] = 1.0
    A_eq[1, H:] = 1.0
    Lw = np.tril(np.ones((H, H)))
    cons = [LinearConstraint(A_eq, [k, k], [k, k]),
            LinearConstraint(np.hstack([Lw, -Lw]), 0.0, np.inf),
            LinearConstraint(np.hstack([np.eye(H), np.eye(H)]), -np.inf, 1.0)]
    res = milp(cost, constraints=cons, integrality=np.ones(2 * H), bounds=Bounds(0, 1),
               options=MILP_OPTIONS)
    assert res.success, res.message
    return max(0.0, -float(res.fun) / k)


def milp_chain(days, rule: str, eta: float = bs.ETA_RT, k: int = K) -> float:
    """Exact reference for feasible_chain on a small window (tests). Adds prefix stock <= k, s = 0 at
    the end, and per day either sum c = sum d = k*y with y in {0,1} ('order') or sum c <= k,
    sum d <= k ('cap').
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    assert rule in CHAIN_RULES, rule
    prices = np.concatenate([np.asarray(p, dtype=float) for _, p in days])
    N, D = prices.size, len(days)
    day_of = np.concatenate([np.full(len(p), i) for i, (_, p) in enumerate(days)])
    ny = D if rule == 'order' else 0
    nv = 2 * N + ny
    cost = np.concatenate([prices / eta, -prices, np.zeros(ny)])
    Lw = np.tril(np.ones((N, N)))
    pre = np.hstack([Lw, -Lw, np.zeros((N, ny))])
    one = np.hstack([np.eye(N), np.eye(N), np.zeros((N, ny))])
    end = np.zeros((1, nv))
    end[0, :N] = 1.0
    end[0, N:2 * N] = -1.0
    cons = [LinearConstraint(pre, 0.0, float(k)),
            LinearConstraint(one, -np.inf, 1.0),
            LinearConstraint(end, 0.0, 0.0)]
    for i in range(D):
        m = (day_of == i).astype(float)
        rc = np.zeros((1, nv))
        rd = np.zeros((1, nv))
        rc[0, :N] = m
        rd[0, N:2 * N] = m
        if rule == 'order':
            rc[0, 2 * N + i] = -float(k)
            rd[0, 2 * N + i] = -float(k)
            cons += [LinearConstraint(rc, 0.0, 0.0), LinearConstraint(rd, 0.0, 0.0)]
        else:
            cons += [LinearConstraint(rc, 0.0, float(k)), LinearConstraint(rd, 0.0, float(k))]
    res = milp(cost, constraints=cons, integrality=np.ones(nv), bounds=Bounds(0, 1),
               options=MILP_OPTIONS)
    assert res.success, res.message
    return -float(res.fun) / k


def _brute_feasible_within(p_day, eta: float = bs.ETA_RT, k: int = 3) -> float:
    """Enumerates every action sequence (3^H) for a short day and small k. Independent of both the DP
    and the MILP.
    """
    p = np.asarray(p_day, dtype=float)
    H = p.size
    idx = np.arange(3 ** H, dtype=np.int64)
    acts = (idx[:, None] // (3 ** np.arange(H, dtype=np.int64))[None, :]) % 3
    ch, dc = acts == 1, acts == 2
    stock = np.cumsum(ch.astype(np.int64) - dc.astype(np.int64), axis=1)
    ok = ((stock.min(axis=1) >= 0) & (stock.max(axis=1) <= k)
          & (ch.sum(axis=1) == k) & (dc.sum(axis=1) == k))
    if not ok.any():
        return 0.0
    val = (dc * p).sum(axis=1) - (ch * p).sum(axis=1) / eta
    return max(0.0, float(val[ok].max()) / k)


# --------------------------------------------------------------- the tables
def _zone_days(df: pd.DataFrame, z: str) -> list:
    s = df[df['zone'] == z].sort_values(['date', 'ora'])
    return [(d, g['price_eur_mwh'].to_numpy(dtype=float)) for d, g in s.groupby('date', sort=True)]


def proxy_bound_table(df: pd.DataFrame, zones=PROXY_ZONES, eta: float = bs.ETA_RT,
                      k: int = K) -> pd.DataFrame:
    """One row per (date, zone): unordered_C, feasible_within (+ raw), the three
    contiguous-block sensitivities, has_prev / has_next, hours_in_day."""
    rows = []
    for z in zones:
        days = _zone_days(df, z)
        for i, (d, p) in enumerate(days):
            prev = days[i - 1] if i > 0 else None
            nxt = days[i + 1] if i + 1 < len(days) else None
            pp = (prev[1] if prev is not None and
                  (pd.Timestamp(d) - pd.Timestamp(prev[0])).days == 1 else None)
            pn = (nxt[1] if nxt is not None and
                  (pd.Timestamp(nxt[0]) - pd.Timestamp(d)).days == 1 else None)
            rows.append({'date': d, 'zone': z, 'hours_in_day': int(p.size),
                         'unordered_C': unordered_C(p, eta, k),
                         'feasible_within': feasible_within_day(p, eta, k),
                         'feasible_within_raw': feasible_within_day(p, eta, k, raw=True),
                         'contiguous_within': ordered_within_day(p, eta, k),
                         'contiguous_carry': ordered_carryover(pp, p, eta, k),
                         'contiguous_carry_next': ordered_carry_next(p, pn, eta, k),
                         'has_prev': bool(pp is not None),
                         'has_next': bool(pn is not None)})
    return pd.DataFrame(rows)


def window_chains(df: pd.DataFrame, table: pd.DataFrame, zones=PROXY_ZONES,
                  eta: float = bs.ETA_RT, k: int = K) -> pd.DataFrame:
    """One row per zone: the two chain totals ('order' and 'cap') next to the sums the identity is
    checked against.
    """
    rows = []
    for z in zones:
        days = _zone_days(df, z)
        t = table[table['zone'] == z]
        co = feasible_chain(days, 'order', eta, k)
        cc = feasible_chain(days, 'cap', eta, k)
        sw = float(t['feasible_within'].sum())
        rows.append({'zone': z, 'n_days': len(days), 'first_date': days[0][0],
                     'last_date': days[-1][0],
                     'sum_unordered': float(t['unordered_C'].sum()),
                     'sum_feasible_within': sw,
                     'chain_order_total': co['total'],
                     'chain_order_identity_gap': co['total'] - sw,
                     'chain_order_midnights_with_stock': co['n_midnight_with_stock'],
                     'chain_order_terminal_finite': co['n_terminal_finite'],
                     'chain_cap_total': cc['total'],
                     'chain_cap_minus_order': cc['total'] - co['total'],
                     'chain_cap_midnights_with_stock': cc['n_midnight_with_stock'],
                     'chain_cap_best_any_terminal': cc['best_any_terminal']})
    return pd.DataFrame(rows)


def overstatement(table: pd.DataFrame, zone: str, col: str) -> dict:
    """Per-day column version: 1 - sum(col) / sum(unordered), levels, floored days."""
    t = table[table['zone'] == zone]
    su, so = float(t['unordered_C'].sum()), float(t[col].sum())
    return {'value': (1.0 - so / su) * 100.0 if su > 0 else float('nan'),
            'sum_ordered': so, 'sum_unordered': su, 'n_days': int(len(t)),
            'level_ordered': float(t[col].mean() * 365.0),
            'level_unordered': float(t['unordered_C'].mean() * 365.0),
            'n_days_ordered_zero': int((t[col] <= 0.0).sum()),
            'n_days_has_prev': int(t['has_prev'].sum())}


def overstatement_total(window: pd.DataFrame, zone: str, col: str) -> dict:
    """Window-total version for the chain rules (no per-day attribution)."""
    r = window[window['zone'] == zone].iloc[0]
    su, so, n = float(r['sum_unordered']), float(r[col]), int(r['n_days'])
    return {'value': (1.0 - so / su) * 100.0 if su > 0 else float('nan'),
            'total': so, 'sum_unordered': su, 'n_days': n,
            'level': so / n * 365.0, 'level_unordered': su / n * 365.0}


# ---------------------------------------------------------------- gate rows
def gate_rows(bundle, seed: int = bs.P2_SEED) -> list:
    """Checks M-1..M-4.
    M-1  the feasible rule, informational only.
    M-2  DP == 0/1 programme on N_MILP_DAYS seeded random zone-days plus every clock-change and
         floor-binding day, and DP == the stored table value.
    M-3  the 'order' chain equals the within-day sum, and 'cap' is at least as large.
    M-4  contiguous <= feasible <= unordered on every zone-day, NaN rows count as violations.
    """
    t, w = bundle['proxy'], bundle['proxy_window']
    obs = {}
    for z in PROXY_ZONES:
        fw = overstatement(t, z, 'feasible_within')
        fc = overstatement_total(w, z, 'chain_order_total')
        cp = overstatement_total(w, z, 'chain_cap_total')
        cw = overstatement(t, z, 'contiguous_within')
        cc = overstatement(t, z, 'contiguous_carry')
        obs[z] = ('feasible within %.1f%% · feasible carry (order rule) %.1f%% · carry-cap '
                  'sensitivity %.1f%% · contiguous within %.1f%% / carry %.1f%% (sensitivities)'
                  % (fw['value'], fc['value'], cp['value'], cw['value'], cc['value']))
    rows = [{'id': 'M-1', 'item': 'feasible-schedule overstatement of the one-cycle proxy, '
             '1 - feasible/unordered on the full window, per zone',
             'observed': obs, 'target': 'reported (informational on the feasible rule; no '
             'expectation is coded anywhere)', 'tolerance': 'informational',
             'passed': True, 'note': ''}]
    # M-2: DP vs the 0/1 programme on seeded random zone-days plus every clock-change
    # and floor-binding day, and the DP value against the stored table value
    rng = np.random.default_rng(seed)
    pick = set(int(i) for i in rng.choice(len(t), size=min(N_MILP_DAYS, len(t)), replace=False))
    special = set(int(i) for i in np.flatnonzero((t['hours_in_day'] != 24).to_numpy()
                                                 | (t['feasible_within_raw'] <= 0.0).to_numpy()))
    n_seed, n_dst = len(pick), int((t['hours_in_day'] != 24).sum())
    n_floor = int((t['feasible_within_raw'] <= 0.0).sum())
    pick |= special
    df = bundle['df']
    diffs, tdiffs, worst = [], [], None
    try:
        for i in sorted(pick):
            r = t.iloc[i]
            p = (df[(df['zone'] == r['zone']) & (df['date'] == r['date'])]
                 .sort_values('ora')['price_eur_mwh'].to_numpy(dtype=float))
            dp, lp = feasible_within_day(p), milp_within_day(p)
            diffs.append(abs(dp - lp))
            tdiffs.append(abs(dp - float(r['feasible_within'])))
            if worst is None or diffs[-1] > worst[0]:
                worst = (diffs[-1], r['date'], r['zone'], dp, lp)
        ok = bool(diffs) and max(diffs) < 1e-6 and max(tdiffs) < 1e-9
        obs2 = ('%d zone-days (%d seeded random + %d clock-change + %d floor-binding, '
                'deduplicated), max |DP - MILP| = %.2e (%s %s: DP %.6f, MILP %.6f); max '
                '|DP - stored table value| = %.1e'
                % (len(diffs), n_seed, n_dst, n_floor, worst[0], worst[1], worst[2], worst[3],
                   worst[4], max(tdiffs)))
    except Exception as exc:                                       # noqa: BLE001
        ok, obs2 = False, 'reference programme not run: %r' % (exc,)
    rows.append({'id': 'M-2', 'item': 'feasible_within_day (DP) equals the exact 0/1 programme '
                 '(scipy HiGHS MILP at mip_rel_gap 0) on %d seeded random real zone-days plus '
                 'every clock-change day and every floor-binding day; the DP equals the '
                 'stored per-day value the tokens read' % N_MILP_DAYS,
                 'observed': obs2, 'target': 'max |DP - MILP| < 1e-6 and max |DP - table| < '
                 '1e-9, every day solved', 'tolerance': '1e-6 / 1e-9', 'passed': ok, 'note': ''})
    # M-3: the identity, checked on what the chain actually sees: no midnight with a
    # reachable positive stock, only s = 0 at the end, a tiny relative gap. 'cap'
    # must be at least as large and must actually carry stock
    def _w(z, col):
        return w.loc[w['zone'] == z, col].iloc[0]
    obs3, ok3 = {}, True
    for z in PROXY_ZONES:
        gap, sw = float(_w(z, 'chain_order_identity_gap')), float(_w(z, 'sum_feasible_within'))
        mid, fin = int(_w(z, 'chain_order_midnights_with_stock')), int(_w(z, 'chain_order_terminal_finite'))
        capm, capmid = float(_w(z, 'chain_cap_minus_order')), int(_w(z, 'chain_cap_midnights_with_stock'))
        nd = int(_w(z, 'n_days'))
        okz = (abs(gap) <= 1e-9 * max(1.0, abs(sw)) and mid == 0 and fin == 1 and capm > -1e-9)
        ok3 &= okz
        obs3[z] = ('gap %.1e (rel %.1e), interior midnights with a reachable positive stock '
                   '%d of %d, terminal stocks reachable %d; cap - order = %.1f, positive stock '
                   'reachable at %d interior midnights under the cap rule'
                   % (gap, gap / max(1.0, abs(sw)), mid, nd - 1, fin, capm, capmid))
    rows.append({'id': 'M-3', 'item': 'carry-over rule as stated: window DP total == sum of the '
                 'floored within-day optima, AND the chain observes no midnight at which a '
                 'positive stock is reachable and only s = 0 reachable at the end (every day '
                 'nets zero); the cap sensitivity is at least as large',
                 'observed': obs3, 'target': 'relative |gap| <= 1e-9, 0 midnights with stock, '
                 '1 reachable terminal stock, cap - order >= 0, all zones',
                 'tolerance': 'relative 1e-9', 'passed': bool(ok3), 'note': ''})
    # M-4: ordering on every zone-day. A NaN row is a violation, not a silent pass
    # (NaN comparisons are False)
    cols = ['unordered_C', 'feasible_within', 'contiguous_within']
    n_nan = int(t[cols].isna().any(axis=1).sum())
    v1 = int((t['contiguous_within'] > t['feasible_within'] + 1e-9).sum())
    v2 = int((t['feasible_within'] > t['unordered_C'] + 1e-9).sum())
    rows.append({'id': 'M-4', 'item': 'on every zone-day: contiguous_within <= feasible_within '
                 '<= unordered_C (a contiguous schedule is feasible; the unordered pick is '
                 'unconstrained), and no zone-day is NaN',
                 'observed': 'violations: contiguous > feasible %d, feasible > unordered %d, '
                             'NaN rows %d, over %d zone-days' % (v1, v2, n_nan, len(t)),
                 'target': '0 / 0 / 0', 'tolerance': '1e-9',
                 'passed': (v1 == 0 and v2 == 0 and n_nan == 0), 'note': ''})
    return rows


# ================================================================ SENSITIVITIES
# Contiguous-block rules. They measure the cost of contiguity, not of feasibility.
#   m8[i]  mean of the 8 contiguous hours starting at position i (ora order)
def rolling_k_mean(p, k: int = K) -> np.ndarray:
    """m8[i] for i in 0..len(p)-k (inclusive); length len(p)-k+1."""
    p = np.asarray(p, dtype=float)
    if p.size < k:
        return np.empty(0)
    c = np.concatenate([[0.0], np.cumsum(p)])
    return (c[k:] - c[:-k]) / float(k)


def ordered_within_day(p_day, eta: float = bs.ETA_RT, k: int = K) -> float:
    """Contiguous-block sensitivity: max over charge start c in [0, H-16] and discharge start
    d in [c+8, H-8] of m8[d] - m8[c]/eta, floored at 0.
    """
    p = np.asarray(p_day, dtype=float)
    H = p.size
    if H < 2 * k:
        return float('nan')
    r = rolling_k_mean(p, k)
    suf = np.maximum.accumulate(r[::-1])[::-1]
    n_c = H - 2 * k + 1
    vals = suf[k:k + n_c] - r[:n_c] / eta
    return max(0.0, float(vals.max()))


def ordered_carryover(p_prev, p_day, eta: float = bs.ETA_RT, k: int = K) -> float:
    """Contiguous-block sensitivity on previous day + this day: charge start c in
    [H_prev-8, H_prev+H-16], discharge start d in [max(c+8, H_prev), H_prev+H-8], floored at 0.
    No previous day: the within-day value.
    """
    if p_prev is None:
        return ordered_within_day(p_day, eta, k)
    pp = np.asarray(p_prev, dtype=float)
    pd_ = np.asarray(p_day, dtype=float)
    Hp, H = pp.size, pd_.size
    if H < 2 * k or Hp < k:
        return float('nan')
    S = np.concatenate([pp, pd_])
    r = rolling_k_mean(S, k)
    suf = np.maximum.accumulate(r[::-1])[::-1]
    cs = np.arange(Hp - k, Hp + H - 2 * k + 1)
    d_first = np.maximum(cs + k, Hp)
    vals = suf[d_first] - r[cs] / eta
    return max(0.0, float(vals.max()))


def ordered_carry_next(p_day, p_next, eta: float = bs.ETA_RT, k: int = K) -> float:
    """Contiguous-block sensitivity, mirror image: charge block inside this day (c in [0, H-8]),
    discharge starts after it (d in [c+8, H-1]) and may run into the next day.
    """
    if p_next is None:
        return ordered_within_day(p_day, eta, k)
    pd_ = np.asarray(p_day, dtype=float)
    pn = np.asarray(p_next, dtype=float)
    H, Hn = pd_.size, pn.size
    if H < 2 * k or Hn < k:
        return float('nan')
    S = np.concatenate([pd_, pn])
    r = rolling_k_mean(S, k)
    suf = np.maximum.accumulate(r[:H][::-1])[::-1]
    cs = np.arange(0, H - k + 1)
    d_first = cs + k
    ok = d_first <= H - 1
    if not ok.any():
        return float('nan')
    vals = suf[d_first[ok]] - r[cs[ok]] / eta
    return max(0.0, float(vals.max()))


def _brute_within(p_day, eta=bs.ETA_RT, k=K) -> float:
    p = np.asarray(p_day, dtype=float)
    H = p.size
    best = -np.inf
    for c in range(0, H - 2 * k + 1):
        for d in range(c + k, H - k + 1):
            best = max(best, p[d:d + k].mean() - p[c:c + k].mean() / eta)
    return max(0.0, float(best))


def _brute_carry(p_prev, p_day, eta=bs.ETA_RT, k=K) -> float:
    S = np.concatenate([np.asarray(p_prev, float), np.asarray(p_day, float)])
    Hp, H = len(p_prev), len(p_day)
    best = -np.inf
    for c in range(Hp - k, Hp + H - 2 * k + 1):
        for d in range(max(c + k, Hp), Hp + H - k + 1):
            best = max(best, S[d:d + k].mean() - S[c:c + k].mean() / eta)
    return max(0.0, float(best))


def _brute_carry_next(p_day, p_next, eta=bs.ETA_RT, k=K) -> float:
    S = np.concatenate([np.asarray(p_day, float), np.asarray(p_next, float)])
    H = len(p_day)
    best = -np.inf
    for c in range(0, H - k + 1):
        for d in range(c + k, H):
            best = max(best, S[d:d + k].mean() - S[c:c + k].mean() / eta)
    return max(0.0, float(best))


def n_pairs_within(H: int, k: int = K) -> int:
    return sum(1 for c in range(0, H - 2 * k + 1) for _ in range(c + k, H - k + 1))
