"""Exact one-cycle battery schedule, an integer-programming reference, and the payoff.

Battery: power 1 unit per period, energy k units, at most one cycle a day (exactly k charges and
k discharges, or nothing). Stock starts and ends the day at 0 and never goes negative, one action
per period. Round-trip efficiency is charged on the buy side, so a delivered unit costs p / eta.
Value = (sum of p at discharges - sum of p at charges / eta) / k, EUR/MWh of capacity per day.

Only numpy at import; scipy is imported inside milp_one_cycle.

Arithmetic is exact. Prices come on a 1e-6 EUR/MWh grid and are held as int64 on a 1e-10 grid
(1e4 of headroom, so a mean of two copies or a 28-day mean stays exact or gets rounded once by
the caller). With eta = 17/20 every comparison is on J = num * sum(P discharged) - den * sum(P
charged), an integer, so a tie is a tie on any machine. Back to float with one division at the end.

Recursion: state (s, c) = stock and charges used, s <= c, terminal state (0, k). Per period: idle,
charge (s+1, c+1) at cost den * P, or discharge (s-1, c) for num * P. One backward pass, vectorised
over days and states, stores the decision under both tie rules (same value function), then two
forward walks from (0, 0) give the two schedules:
  tie='idle'    act only when strictly better than idling (default)
  tie='action'  act when at least as good as idling
`tied` = the two schedules differ. On an exact charge vs discharge tie both rules charge; those
ties are counted separately because `tied` can't see them.

A plan that doesn't cycle (forecast value not strictly positive) is all idle, pays 0 and is never
counted as tied.

Guards raise tagged errors, not asserts (python -O strips asserts): DP01-DP09 inputs and
invariants, SC01-SC04 schedules, AL01-AL04 alignment, ML01-ML04 integer programme, BF01 brute force.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

GRID = 10 ** 10                     # integer units per EUR/MWh
FILE_STEP = 10 ** 4                 # a file price (1e-6 grid) is a multiple of this on the carry grid
NEG = -(1 << 62)                    # int64 infeasibility sentinel
_NEG_HALF = NEG // 2
LIMIT = 1 << 61                     # every feasible value-to-go stays below this in magnitude
TIES = ('idle', 'action')
N_SLOTS = 96                        # wall-clock quarter-hours: hour_local x 4 + (q - 1)
CHUNK_BYTES = 48_000_000            # decision table size per batch chunk

_MASKS: Dict[Tuple[int, int], np.ndarray] = {}


class DispatchError(ValueError):
    """An input, a schedule or a result broke one of the tagged guards."""


# ------------------------------------------------------------------ inputs
def eta_fraction(eta) -> Tuple[int, int]:
    """eta as the exact fraction num/den (0.85 -> 17, 20). DP04 unless 0 < eta <= 1 and num/den == eta."""
    if isinstance(eta, (bool, np.bool_)):
        raise DispatchError(f'DP04: eta {eta!r} is not a number')
    try:
        fr = Fraction(float(eta) if isinstance(eta, np.floating) else eta).limit_denominator(10 ** 6)
    except (TypeError, ValueError) as exc:
        raise DispatchError(f'DP04: eta {eta!r} is not a number') from exc
    if not 0 < fr <= 1 or fr.numerator / fr.denominator != float(eta):
        raise DispatchError(f'DP04: eta {eta!r} is not a fraction in (0, 1] with a small denominator')
    return fr.numerator, fr.denominator


def to_grid(p) -> np.ndarray:
    """Float EUR/MWh to int64 on the 1e-10 grid. DP01 if not finite, DP02 unless every value
    round-trips exactly (a tolerance would let 0.1 + 0.2 through).
    """
    a = np.asarray(p, dtype=np.float64)
    if a.size == 0 or not np.isfinite(a).all():
        raise DispatchError('DP01: prices must be a non-empty array of finite values')
    if float(np.abs(a).max()) * GRID >= LIMIT:          # beyond it the int64 cast would wrap silently
        raise DispatchError(f'DP05: a price of {float(np.abs(a).max()):.3g} EUR/MWh is outside the exact range')
    u = np.rint(a * 1e10)
    if not np.array_equal(u / 1e10, a):
        bad = int(np.flatnonzero(u / 1e10 != a)[0])
        raise DispatchError(f'DP02: price {a.flat[bad]!r} does not sit on the 1e-10 EUR/MWh grid')
    return u.astype(np.int64)


def on_file_grid(P10) -> bool:
    """True when every integer price is a multiple of 1e-6 EUR/MWh (the clean file's grid)."""
    return bool((np.asarray(P10, dtype=np.int64) % FILE_STEP == 0).all())


def value_from_J(J, k: int, num: int) -> float:
    """The value in EUR/MWh of capacity per day, one correctly rounded division of integers."""
    return int(J) / (int(num) * GRID * int(k))


def _check_int(P, what: str) -> np.ndarray:
    P = np.asarray(P)
    if P.dtype != np.int64:
        raise DispatchError(f'DP09: {what} must be int64 on the 1e-10 grid, got {P.dtype}')
    return P


def _check_k(k, T: int) -> int:
    if isinstance(k, bool) or int(k) != k or int(k) < 1:
        raise DispatchError(f'DP03: k must be a whole number >= 1, got {k!r}')
    if T < 2 * int(k):
        raise DispatchError(f'DP03: {T} periods cannot hold {k} charges and {k} discharges')
    return int(k)


def _check_overflow(P: np.ndarray, k: int, num: int, den: int) -> None:
    pmax = max(abs(int(P.max())), abs(int(P.min()))) if P.size else 0     # Python ints: |INT64_MIN| stays positive
    if pmax * (int(num) + int(den)) * (2 * k + 1) >= LIMIT:
        raise DispatchError(f'DP05: prices up to {pmax / GRID:.1f} EUR/MWh at k={k} could overflow int64')


def _feasible(T: int, k: int) -> np.ndarray:
    """F[t, s, c]: (s, c) can still reach (0, k) by the end of the day from period t."""
    key = (T, k)
    if key not in _MASKS:
        t = np.arange(T + 1)[:, None, None]
        s = np.arange(k + 1)[None, :, None]
        c = np.arange(k + 1)[None, None, :]
        _MASKS[key] = (s <= c) & (2 * (k - c) + s <= T - t)
    return _MASKS[key]


# ------------------------------------------------------------------ the recursion
def _backward(gain: np.ndarray, cost: np.ndarray, k: int, neg) -> Tuple[np.ndarray, np.ndarray]:
    """One backward pass over a batch (D, T). Returns (value at (0,0), decision codes (D,T,K,K)).

    Code bits: 0-1 the action under tie='idle' (0 idle, 1 charge, 2 discharge); 2-3 the action
    under tie='action'; 4 an exact charge-versus-discharge tie; 5 an exact idle-versus-action tie."""
    D, T = gain.shape
    K = k + 1
    F = _feasible(T, k)
    V = np.full((D, K, K), neg, dtype=gain.dtype)
    V[:, 0, k] = 0
    C = np.empty_like(V)
    X = np.empty_like(V)
    dec = np.zeros((D, T, K, K), dtype=np.uint8)
    one, two = np.uint8(1), np.uint8(2)
    for t in range(T - 1, -1, -1):
        C.fill(neg)
        X.fill(neg)
        C[:, :k, :k] = V[:, 1:, 1:] - cost[:, t][:, None, None]
        X[:, 1:, :] = V[:, :k, :] + gain[:, t][:, None, None]
        first = C >= X                                      # charge first on an exact tie
        A = np.where(first, C, X)
        act = np.where(first, one, two)
        dec[:, t] = (np.where(A > V, act, np.uint8(0))
                     | (np.where(A >= V, act, np.uint8(0)) << 2)
                     | ((C == X).astype(np.uint8) << 4)
                     | ((A == V).astype(np.uint8) << 5))
        V = np.maximum(V, A)
        V[:, ~F[t]] = neg
    return V[:, 0, 0].copy(), dec


def _walk(dec: np.ndarray, k: int, shift: int) -> Dict[str, np.ndarray]:
    """Forward reconstruction from (0, 0) at the first period under one tie rule."""
    D, T = dec.shape[:2]
    rows = np.arange(D)
    s = np.zeros(D, dtype=np.int64)
    c = np.zeros(D, dtype=np.int64)
    sched = np.zeros((D, T), dtype=np.int8)
    n_idle_ties = np.zeros(D, dtype=np.int64)
    n_cd_ties = np.zeros(D, dtype=np.int64)
    for t in range(T):
        code = dec[rows, t, s, c]
        a = (code >> shift) & 3
        n_idle_ties += (code >> 5) & 1
        n_cd_ties += ((code >> 4) & 1) & (a != 0)
        sched[:, t] = (a == 1).astype(np.int8) - (a == 2).astype(np.int8)
        s += (a == 1)
        s -= (a == 2)
        c += (a == 1)
    if not ((s == 0) & (c == k)).all():
        raise DispatchError('DP07: a reconstructed schedule did not end at stock 0 with k charges')
    return {'schedule': sched, 'idle_ties': n_idle_ties, 'cd_ties': n_cd_ties}


def score_int(schedule, P10, num: int, den: int) -> np.ndarray:
    """J of each schedule at integer prices: num x sum(P at discharges) - den x sum(P at charges)."""
    S = np.atleast_2d(np.asarray(schedule))
    P = np.atleast_2d(_check_int(P10, 'prices'))
    return (int(num) * np.where(S == -1, P, 0).sum(axis=1)
            - int(den) * np.where(S == 1, P, 0).sum(axis=1)).astype(np.int64)


def solve_batch_int(P10, k: int, num: int, den: int) -> Dict[str, Any]:
    """The exact optimiser on a batch of days of one length. P10: int64 (D, T) or (T,).

    Returns {'J' (D,) int64, 'schedule_idle', 'schedule_action' (D, T) int8, 'tied' (D,) bool,
    'cd_ties_idle', 'cd_ties_action', 'idle_ties' (D,) int64}. Every schedule is re-scored on its
    planning prices and must equal J exactly (DP07)."""
    P = _check_int(P10, 'prices')
    if P.ndim == 1:
        P = P[None, :]
    if P.ndim != 2 or P.shape[0] == 0:
        raise DispatchError('DP01: prices must be (days, periods)')
    D, T = P.shape
    k = _check_k(k, T)
    _check_overflow(P, k, num, den)
    chunk = max(1, CHUNK_BYTES // (T * (k + 1) ** 2))
    out: Dict[str, list] = {key: [] for key in ('J', 'schedule_idle', 'schedule_action', 'cd_ties_idle',
                                                  'cd_ties_action', 'idle_ties')}
    for lo in range(0, D, chunk):
        Pc = P[lo:lo + chunk]
        J, dec = _backward(int(num) * Pc, int(den) * Pc, k, np.int64(NEG))
        idle, action = _walk(dec, k, 0), _walk(dec, k, 2)
        for name, walk in (('idle', idle), ('action', action)):
            if not np.array_equal(score_int(walk['schedule'], Pc, num, den), J):
                raise DispatchError(f'DP07: a {name} schedule does not re-score to the optimiser value')
        out['J'].append(J)
        out['schedule_idle'].append(idle['schedule'])
        out['schedule_action'].append(action['schedule'])
        out['cd_ties_idle'].append(idle['cd_ties'])
        out['cd_ties_action'].append(action['cd_ties'])
        out['idle_ties'].append(idle['idle_ties'])
    res = {key: np.concatenate(val) for key, val in out.items()}
    res['tied'] = (res['schedule_idle'] != res['schedule_action']).any(axis=1)
    if not np.array_equal(res['tied'], res['idle_ties'] > 0):
        raise DispatchError('DP07: the tied flag disagrees with the idle-versus-action ties on the path')
    return res


def solve_batch_float(p, k: int, eta: float) -> Dict[str, Any]:
    """Same recursion in float64, only used to count the plans a float run would decide differently.
    J = sum(p at discharges) - sum(p at charges) / eta.
    """
    P = np.atleast_2d(np.asarray(p, dtype=np.float64))
    if not np.isfinite(P).all():
        raise DispatchError('DP01: prices must be finite')
    D, T = P.shape
    k = _check_k(k, T)
    J, dec = _backward(P, P / float(eta), k, -np.inf)
    idle, action = _walk(dec, k, 0), _walk(dec, k, 2)
    return {'J': J, 'schedule_idle': idle['schedule'], 'schedule_action': action['schedule'],
            'tied': (idle['schedule'] != action['schedule']).any(axis=1)}


def solve_one_cycle(p, k: int, eta: float = 0.85, tie: str = 'idle', *,
                    arithmetic: str = 'exact') -> Tuple[float, np.ndarray, bool]:
    """(raw value, schedule, tied) for one day. Nothing is floored here, the caller floors the ceiling.

    schedule: +1 charge, -1 discharge, 0 idle, one entry per period. arithmetic='float' runs the
    float recursion for comparison; the default is exact.
    """
    if tie not in TIES:
        raise DispatchError(f'DP06: tie must be one of {TIES}, got {tie!r}')
    if arithmetic == 'exact':
        num, den = eta_fraction(eta)
        res = solve_batch_int(to_grid(p), k, num, den)
        value = value_from_J(res['J'][0], k, num)
    elif arithmetic == 'float':
        res = solve_batch_float(p, k, eta)
        value = float(res['J'][0]) / int(k)
    else:
        raise DispatchError(f"DP06: arithmetic must be 'exact' or 'float', got {arithmetic!r}")
    return value, res[f'schedule_{tie}'][0].copy(), bool(res['tied'][0])


def solve_one_cycle_int(P10, k: int, num: int, den: int, tie: str = 'idle') -> Tuple[int, np.ndarray, bool]:
    """(J, schedule, tied) on integer prices: the entry point that keeps a forecast in integers."""
    if tie not in TIES:
        raise DispatchError(f'DP06: tie must be one of {TIES}, got {tie!r}')
    res = solve_batch_int(P10, k, num, den)
    return int(res['J'][0]), res[f'schedule_{tie}'][0].copy(), bool(res['tied'][0])


# ------------------------------------------------------------------ pay-off
def plan_and_pay_batch_int(F10, P10, k: int, num: int, den: int) -> Dict[str, Any]:
    """Plan on forecasts F10, pay at realised prices P10, both int64 (D, T) of one day length.

    A plan cycles only when its forecast J is strictly positive; otherwise it is all idle, pays 0
    and is not tied. Realised values are unfloored. Returns, per day: 'planned_J', 'cycled', and for
    each rule r in (idle, action): 'realised_J_r', 'schedule_r'; plus 'tied', 'cd_ties_idle',
    'cd_ties_action'."""
    F = np.atleast_2d(_check_int(F10, 'forecast'))
    P = np.atleast_2d(_check_int(P10, 'prices'))
    if F.shape != P.shape:
        raise DispatchError(f'DP08: forecast {F.shape} and realised {P.shape} differ in shape')
    plan = solve_batch_int(F, k, num, den)
    _check_overflow(P, int(k), num, den)                 # the realised re-score runs in int64 too
    cycled = plan['J'] > 0
    out: Dict[str, Any] = {'planned_J': plan['J'], 'cycled': cycled,
                           'tied': plan['tied'] & cycled,
                           'cd_ties_idle': np.where(cycled, plan['cd_ties_idle'], 0),
                           'cd_ties_action': np.where(cycled, plan['cd_ties_action'], 0)}
    for rule in TIES:
        sched = np.where(cycled[:, None], plan[f'schedule_{rule}'], np.int8(0)).astype(np.int8)
        out[f'schedule_{rule}'] = sched
        out[f'realised_J_{rule}'] = np.where(cycled, score_int(sched, P, num, den), 0).astype(np.int64)
    return out


def plan_and_pay(forecast, realised, k: int, eta: float = 0.85,
                 tie: str = 'idle') -> Tuple[float, float, bool, bool, np.ndarray]:
    """(planned value, realised value, cycled, tied, schedule) for one day, exact arithmetic.

    Plans on `forecast`, cycles only if the forecast value is strictly positive, pays the plan at
    `realised` prices, unfloored."""
    if tie not in TIES:
        raise DispatchError(f'DP06: tie must be one of {TIES}, got {tie!r}')
    num, den = eta_fraction(eta)
    res = plan_and_pay_batch_int(to_grid(forecast), to_grid(realised), k, num, den)
    return (value_from_J(res['planned_J'][0], k, num), value_from_J(res[f'realised_J_{tie}'][0], k, num),
            bool(res['cycled'][0]), bool(res['tied'][0]), res[f'schedule_{tie}'][0].copy())


def ceiling_violations(ceiling_J, realised_J) -> np.ndarray:
    """Indices where a plan's realised J beats the floored ceiling max(0, ceiling J). Should be empty."""
    c = np.maximum(np.asarray(ceiling_J, dtype=np.int64), 0)
    r = np.asarray(realised_J, dtype=np.int64)
    return np.flatnonzero(r > c)


def validate_schedule(schedule, k: int) -> list:
    """Every problem with a schedule, tagged. Empty list = a legal one-cycle schedule or all idle."""
    s = np.asarray(schedule)
    out = []
    if s.ndim != 1 or not np.isin(s, (-1, 0, 1)).all():
        return ['SC01: values outside {-1, 0, 1}']
    n_c, n_d = int((s == 1).sum()), int((s == -1).sum())
    if (n_c, n_d) not in ((int(k), int(k)), (0, 0)):
        out.append(f'SC02: {n_c} charges and {n_d} discharges, expected {k} and {k} or none')
    stock = np.cumsum(s)
    if stock.size and stock.min() < 0:
        out.append('SC03: the stock goes negative (a discharge before its charge)')
    if stock.size and stock.max() > int(k):
        out.append(f'SC04: the stock exceeds the energy {k}')
    return out


def check_schedule(schedule, k: int) -> None:
    problems = validate_schedule(schedule, k)
    if problems:
        raise DispatchError(problems[0])


# ------------------------------------------------------------------ alignment and proxy
def _slot_ids(slot_ids, what: str) -> np.ndarray:
    """Slot ids as int64; AL01 on a fractional id (5.7 would otherwise be read as slot 5)."""
    raw = np.asarray(slot_ids)
    if raw.size and raw.dtype.kind == 'f' and (~np.isfinite(raw) | (raw != np.floor(raw))).any():
        raise DispatchError(f'AL01: a {what} id is not a whole number')
    return raw.astype(np.int64)


def slot_table(slot_ids, values) -> Tuple[np.ndarray, np.ndarray]:
    """(sum per wall-clock slot, copies per slot) over the 96 slots hour_local x 4 + (q - 1).

    A clock-change day holds two copies of hour 2 (100 periods) or none (92 periods)."""
    ids = _slot_ids(slot_ids, 'slot')
    vals = np.asarray(values)
    if ids.ndim != 1 or ids.size != vals.size:
        raise DispatchError('AL03: slots and prices differ in length')
    if ids.size and (ids.min() < 0 or ids.max() >= N_SLOTS):
        raise DispatchError(f'AL01: a slot id outside 0..{N_SLOTS - 1}')
    dtype = np.int64 if vals.dtype.kind in 'iu' else np.float64          # any integer prices take the exact path
    sums = np.zeros(N_SLOTS, dtype=dtype)
    np.add.at(sums, ids, vals.astype(dtype))
    counts = np.bincount(ids, minlength=N_SLOTS).astype(np.int64)
    return sums, counts


def align_curve(src_slots, src_prices, tgt_slots) -> np.ndarray:
    """The source day's curve on the target day's slots, aligned on (hour_local, q).

    A duplicated source hour contributes the mean of its two copies (exact on the integer grid,
    AL04 otherwise). A target slot the source lacks is an error (AL02), unless the target lacks it
    too, which it then never asks for. A duplicated target hour takes the source's single hour twice."""
    sums, counts = slot_table(src_slots, src_prices)
    tgt = _slot_ids(tgt_slots, 'target slot')
    if tgt.size and (tgt.min() < 0 or tgt.max() >= N_SLOTS):
        raise DispatchError(f'AL01: a target slot id outside 0..{N_SLOTS - 1}')
    missing = sorted(set(tgt[counts[tgt] == 0].tolist()))
    if missing:
        raise DispatchError(f'AL02: the source has no price for target slots {missing}')
    if sums.dtype == np.int64:
        if (sums % np.maximum(counts, 1) != 0).any():
            raise DispatchError('AL04: a mean of copies is not exact on the integer grid')
        curve = sums // np.maximum(counts, 1)
    else:
        curve = sums / np.maximum(counts, 1)
    return curve[tgt]


def unordered_proxy_int(P10, k: int, num: int, den: int) -> int:
    """max(0, num x sum(top k) - den x sum(bottom k)): the ordering ignored, in J units."""
    s = np.sort(_check_int(P10, 'prices'))
    k = _check_k(k, s.size)                             # k = 0 would read s[-0:], the whole day
    _check_overflow(s, k, num, den)
    return max(0, int(num) * int(s[-k:].sum()) - int(den) * int(s[:k].sum()))


def unordered_proxy(p, k: int, eta: float = 0.85) -> float:
    """max(0, mean of the k dearest - mean of the k cheapest / eta), EUR/MWh of capacity."""
    num, den = eta_fraction(eta)
    return value_from_J(unordered_proxy_int(to_grid(p), k, num, den), k, num)


# ------------------------------------------------------------------ references
def milp_one_cycle(p, k: int, eta: float = 0.85) -> float:
    """Raw optimum of a forced one-cycle day by integer programming (scipy milp, HiGHS).

    Floats on the raw prices and nothing shared with the integer path, so comparing the two also
    checks the grid conversion. Binaries c_t, d_t; sum c = sum d = k; running stock >= 0;
    c_t + d_t <= 1; mip_rel_gap 0. The solution is rounded to 0/1, checked against the constraints
    and re-scored. HiGHS keeps an absolute gap scipy doesn't expose, so this is a reference at about
    1e-6, not an exact result.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    a = np.asarray(p, dtype=np.float64)
    T = a.size
    k = _check_k(k, T)
    eta = float(eta)
    cost = np.concatenate([a / eta, -a])
    counts = np.zeros((2, 2 * T))
    counts[0, :T] = 1.0
    counts[1, T:] = 1.0
    lower = np.tril(np.ones((T, T)))
    constraints = [LinearConstraint(counts, [k, k], [k, k]),
                   LinearConstraint(np.hstack([np.eye(T), np.eye(T)]), -np.inf, 1.0),
                   LinearConstraint(np.hstack([lower, -lower]), 0.0, np.inf)]
    res = milp(cost, constraints=constraints, integrality=np.ones(2 * T), bounds=Bounds(0.0, 1.0),
               options={'mip_rel_gap': 0.0})
    if res.status != 0 or res.x is None:
        raise DispatchError(f'ML01: the integer programme did not solve (status {res.status}: {res.message})')
    x = np.rint(res.x)
    if np.abs(res.x - x).max() > 1e-6:
        raise DispatchError('ML02: the integer programme returned a fractional solution')
    c, d = x[:T].astype(int), x[T:].astype(int)
    stock = np.cumsum(c - d)
    if c.sum() != k or d.sum() != k or (c + d).max() > 1 or stock.min() < 0:
        raise DispatchError('ML03: the rounded solution breaks a constraint')
    J = float(a[d == 1].sum() - a[c == 1].sum() / eta)
    if abs(J + float(res.fun)) > 1e-6 * (1.0 + float(np.abs(a).sum())):
        raise DispatchError(f'ML04: the re-scored solution {J!r} differs from the solver objective {-res.fun!r}')
    return J / k


def brute_force_one_cycle(p, k: int, eta: float = 0.85) -> float:
    """Exhaustive raw optimum for k <= 2 on at most 12 periods, in floats. A second check on the recursion."""
    a = [float(v) for v in np.asarray(p, dtype=np.float64)]
    T = len(a)
    if int(k) > 2 or T > 12:
        raise DispatchError(f'BF01: brute force is for k <= 2 on at most 12 periods, got k={k}, T={T}')
    k = _check_k(k, T)
    best = None
    for charges in itertools.combinations(range(T), k):
        rest = [t for t in range(T) if t not in charges]
        for discharges in itertools.combinations(rest, k):
            s = np.zeros(T, dtype=int)
            s[list(charges)] = 1
            s[list(discharges)] = -1
            if np.cumsum(s).min() < 0:
                continue
            j = sum(a[t] for t in discharges) - sum(a[t] for t in charges) / float(eta)
            best = j if best is None or j > best else best
    return best / k
