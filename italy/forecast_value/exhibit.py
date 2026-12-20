"""Value of a forecast measured through the battery schedule it feeds.

Computes the output pack only; the render and the write-up read the pack and never recompute.

For each delivery day and zone: an exact one-cycle schedule at quarter-hour resolution (k = 8 is a
2-hour battery, 16 a 4-hour, 32 an 8-hour; eta = 17/20 on the buy side). The ceiling is the
schedule solved on realised prices, floored at zero. Three naive forecasts (yesterday's curve,
same weekday last week, per-slot 28-day mean) each plan the same schedule, which is then paid at
realised prices, unfloored. Captured share = sum of realised values / sum of ceiling values. The
second reading puts each forecast's error next to its value, in total and day by day.

Exact arithmetic: prices on the 1e-6 grid are held as int64 on the 1e-10 grid, forecasts are built
in integers (the 28-day mean rounds half up, (2S + n) // (2n)), the optimiser is common.dispatch,
and sums across days are Python ints.

Checks before anything is written: inputs (I01-I15), the quarter-hour validation report (V10-V15),
reconciliation R-1..R-7 and G-1..G-5. Any failure writes nothing.

Run:  python -B exhibit.py --clean <quarter-hour csv> --hourly <hourly csv>
      --expected-last-day YYYY-MM-DD --brief-sha <sha256 of the spec file>
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import io
import json
import math
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

LANE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LANE_ROOT))

import numpy as np                                          # noqa: E402
import pandas as pd                                         # noqa: E402

from common import calendar_it_mgp as cal                   # noqa: E402
from common import derive_clean_gme as drv                  # noqa: E402
from common import dispatch as dp                           # noqa: E402
from common import exhibit_pack as xp                       # noqa: E402
from common import paths                                    # noqa: E402
from common import qu4nt_theme as theme                     # noqa: E402
from common import voice_lint                               # noqa: E402
from common.adapters import gme_mgp                         # noqa: E402

inference = paths.load_framework_module('s22_inference')
trade = paths.load_framework_module('s3_trade_inference')
FRAMEWORK = ('s22_inference', 's3_canonical', 's3_trade_inference')

POST_ID = 'Q02_forecast_value_bracket'
HERO_ZONE = 'SUD'
HERO_K = 8
DURATIONS = (8, 16, 32)
HOURS = {8: 2, 16: 4, 32: 8}
SUFFIX = {8: '', 16: '_4h', 32: '_8h'}
ETA = 0.85
ETA_NUM, ETA_DEN = dp.eta_fraction(ETA)                      # 17, 20
FORECASTS = ('lag1', 'lag7', 'mean28')
LAGS = {'lag1': 1, 'lag7': 7}
MEAN_WINDOW = 28
BURN_IN = 28
REPS = 4999
CI_LEVEL = 0.95
MILP_DAYS = 20
PROBE_DAYS = 5
TIE_BAND_POINTS = 2
SCRATCH_END = '2026-08-26'                                   # end of the first exploratory window
SENSITIVITY_DAYS = ('2026-03-30', '2026-04-05')              # targets whose lag source is the 23-hour day
UNIT = {k: ETA_NUM * dp.GRID * k for k in DURATIONS}         # J -> EUR/MWh of capacity a day

# The only numbers typed here besides the parameters: reconciliation targets from the earlier
# hourly study, never a source for an output number.
P2_TARGETS = {'r1': {'window': ('2024-01-01', '2026-08-26'), 'k': 8, 'tol_pp': 0.05,
                     'targets': {'SUD': 5.8, 'SICI': 6.8}},
              'r2': {'window': ('2025-10-01', '2026-08-26'), 'zones': ('SUD', 'CALA', 'SICI'),
                     'qh_zeros': 815, 'hourly_zeros_x4': 688}}
REQUIRED_GATES = ('R-1', 'R-2', 'R-3', 'R-4', 'R-5', 'R-6', 'R-7')
# G-2 recomputes the aggregates from the saved arrays, G-3 checks the example-day rule, G-4 the coherence
# of revenue_gap_ew_vw; G-1 (a baseline pack reproduces) runs when main() is given one
SESSION_B_GATES = ('G-2', 'G-3', 'G-4')
# G-5: persistence's forecast at its dearest buy, recomputed from the saved example-day arrays
SESSION_C_GATES = ('G-5',)

FORBIDDEN_NAMES = ()                                         # names to keep out of every output string
PHRASES = {'lag1': 'persistence', 'lag7': 'weekly persistence',
           'mean28': f'a {MEAN_WINDOW}-day average'}         # the digits come from the window itself
MONTHS = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')

# example-day rule, fixed in advance
EX3_RULE = ("a scored day qualifies when (a) persistence's daily MAE is at most half the 28-day average's, "
            "(b) the 28-day average's realised value exceeds persistence's under both tie rules and (c) "
            "persistence's forecast optimum is untied; the pick is the qualifying day with the largest realised "
            "value of the 28-day average minus that of persistence under the default tie rule, ties to the earliest")
EX3_BAND = (10, 90)                                          # percentiles of the 28 window days, per slot
# the price panel is 709 px tall; the y limits leave room for the annotation above and the legend below,
# and are stored in the pack so the render never derives them
EX3_PANEL_PX = 709
EX3_ROOM_TOP_PX = 66                                         # the annotation block above the highest value
EX3_ROOM_LEGEND_PX = 120                                     # the legend rows below the lowest line
EX3_ROOM_BAND_PX = 30                                        # the range wash clears the panel floor
EX3_TICK_STEP = 50

# the only caution strings allowed into a pack
CAUTIONS = {
    'stale_data': 'Data end <last_delivery_day>: the latest published delivery day was not available at compute time.',
    'mock': 'Mock render: numbers are from a stale window ending <last_delivery_day>.',
    'moment_delicensed': 'Daily values: the tail index sits at the variance cliff, so the bootstrap intervals '
                         'are stated with caution.',
    'tie_band': "Tie rule: persistence's share moves <tie_band_lo> to <tie_band_hi> across the two tie rules.",
    'ranking_not_licensed': 'The value ranking changes with the tie rule, so no ranking is claimed.',
    'revenue_gap_tie_band': ('Tie rule: the gap is <revenue_gap_ew_vw> or <revenue_gap_ew_vw_action> across the '
                             'two tie rules.'),
    'abstain_*': '<stat_label>: the primitive returned no value, so the number is withheld.'}
CAUTION_ON_ASSET = {'stale_data': True, 'mock': True, 'tie_band': True, 'ranking_not_licensed': True,
                    'revenue_gap_tie_band': True, 'moment_delicensed': False, 'abstain_*': False}
# abstain labels; a withheld number with no label here stops the run
ABSTAIN_LABELS = {'gap_ci': 'Daily gap interval',
                  'diff_mean28_minus_lag1_ci': 'Value difference interval',
                  'diff_mae_lag1_minus_mean28_ci': 'Error difference interval',
                  'share_se': 'Share standard error',
                  'pair_agreement_boot': 'Agreement interval', 'pair_agreement_wilson': 'Agreement interval',
                  'pair2_agreement_boot': 'Agreement interval', 'pair2_agreement_wilson': 'Agreement interval',
                  'gap_moment_nu': 'Tail index', 'value_diff_moment_nu': 'Tail index',
                  'share_z_moment_nu': 'Tail index', 'mae_diff_moment_nu': 'Tail index'}
MOMENT_SERIES = ('gap', 'value_diff', 'share_z', 'mae_diff')

for _key, _template in CAUTIONS.items():                    # every fixed string passes the screen
    voice_lint.assert_voice(_template, names=FORBIDDEN_NAMES, where=f'caution {_key}')
for _label in set(ABSTAIN_LABELS.values()):
    voice_lint.assert_voice(_label, names=FORBIDDEN_NAMES, where='abstain label')

_SPAN_LINE = re.compile(r'^Span:\s*(\d{4}-\d\d-\d\d)\s*→\s*(\d{4}-\d\d-\d\d)\s*·\s*quarter-hour files parsed:\s*(\d+)'
                        r'\s*·\s*rows:\s*(\d+)\s*·\s*distinct dates:\s*(\d+)\s*$')
_WINDOW_LINE = re.compile(r'^Window:\s*(\S+)\s*→\s*(\S+)\s*·\s*hourly files parsed:\s*(\d+)'
                          r'\s*·\s*rows:\s*(\d+)\s*$')
_OVERALL_LINE = re.compile(r'^Overall:\s*\*\*(\w+)\*\*\s*$')

EXIT_VALIDATION = 3
EXIT_RECONCILIATION = 4
EXIT_FONTS = 5


class ExhibitError(RuntimeError):
    """An input did not describe itself the way its manifest says it does."""


class ValidationGateError(ExhibitError):
    """A validation report is missing, not GREEN, or about another window."""


class ReconciliationError(RuntimeError):
    """A reconciliation gate failed, or the data hit a case no fixed string covers."""


# ------------------------------------------------------------------- inputs
def _canon():
    return paths.load_framework_module('s3_canonical')


def _report_lines(report_path: Path) -> List[str]:
    if not report_path.is_file():
        raise ValidationGateError(f'V10: no validation report at {paths.lane_relative(report_path)}; '
                                  f'derive the clean file before computing on it')
    return [line.strip() for line in report_path.read_text(encoding='utf-8').splitlines()]


def read_validation_qh(report_path: Path, manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """The quarter-hour validation gate: GREEN, and about this window, row count and day count."""
    lines = _report_lines(report_path)
    overall = next((m.group(1) for m in map(_OVERALL_LINE.match, lines) if m), None)
    span = next((m for m in map(_SPAN_LINE.match, lines) if m), None)
    if overall != 'GREEN':
        raise ValidationGateError(f'V11: the quarter-hour report says {overall!r}, not GREEN')
    if span is None:
        raise ValidationGateError('V12: the quarter-hour report carries no Span line to check')
    first, last, _parsed, rows, dates = span.groups()
    if [first, last] != list(manifest['window']):
        raise ValidationGateError(f'V13: the report spans {first}..{last}, the clean file declares '
                                  f'{manifest["window"][0]}..{manifest["window"][1]}')
    if int(rows) != int(manifest['rows']):
        raise ValidationGateError(f'V14: the report counts {rows} rows, the clean file holds {manifest["rows"]}')
    if int(dates) != int(manifest['n_days']):
        raise ValidationGateError(f'V15: the report counts {dates} dates, the clean file holds {manifest["n_days"]}')
    return {'report': paths.lane_relative(report_path), 'sha256': _canon().sha256_file(report_path),
            'overall': 'GREEN'}


def read_validation_hourly(report_path: Path, manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """Gate on the hourly companion file: GREEN, and about its window and rows."""
    lines = _report_lines(report_path)
    overall = next((m.group(1) for m in map(_OVERALL_LINE.match, lines) if m), None)
    window = next((m for m in map(_WINDOW_LINE.match, lines) if m), None)
    if overall != 'GREEN':
        raise ValidationGateError(f'V11: the hourly report says {overall!r}, not GREEN')
    if window is None:
        raise ValidationGateError('V12: the hourly report carries no Window line to check')
    first, last, _parsed, rows = window.groups()
    if [first, last] != list(manifest['window']) or int(rows) != int(manifest['rows']):
        raise ValidationGateError(f'V13: the hourly report describes {first}..{last} with {rows} rows, the '
                                  f'companion declares {manifest["window"]} with {manifest["rows"]}')
    return {'report': paths.lane_relative(report_path), 'sha256': _canon().sha256_file(report_path),
            'overall': 'GREEN'}


def _pinned(path, granularity: str, tag: str) -> Tuple[Path, Dict[str, Any]]:
    """A clean file with its manifest, its sha256 pin and its name rule (I01-I05)."""
    target = paths.require_in_lane(path)
    manifest_path = target.with_name(target.name + drv.MANIFEST_SUFFIX)
    if not target.is_file():
        raise ExhibitError(f'I01: no {tag} clean file at {paths.lane_relative(target)}')
    if not manifest_path.is_file():
        raise ExhibitError(f'I02: the {tag} clean file has no sidecar manifest: {manifest_path.name}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    actual = _canon().sha256_file(target)
    if actual != manifest['sha256']:
        raise ExhibitError(f'I03: {target.name} hashes to {actual[:12]} but its manifest pins {manifest["sha256"][:12]}')
    if target.name != drv.out_name(manifest['last_day'], granularity=granularity):
        raise ExhibitError(f'I04: {target.name} breaks the name rule for last day {manifest["last_day"]}')
    if not isinstance(manifest.get('fetch_ran'), bool):
        raise ExhibitError(f'I05: the {tag} manifest records fetch_ran={manifest.get("fetch_ran")!r}; '
                           f'the pack needs the provenance flag as a boolean')
    return target, manifest


def load_inputs(clean, hourly, expected_last_day, *, brief_sha: Optional[str], brief=None,
                allow_fallback: bool = False, report=None, hourly_report=None, store_dir=None) -> Dict[str, Any]:
    """Resolve and gate every input, in order, before a single statistic is computed."""
    qh_path, manifest = _pinned(clean, 'qh', 'quarter-hour')
    if manifest.get('granularity') != 'PT15' or 'period_census' not in manifest:
        raise ExhibitError('I13: the quarter-hour manifest carries no PT15 granularity or no period census')
    report_path = (paths.require_in_lane(report) if report is not None
                   else qh_path.parent.parent / 'qa' / drv.report_name(manifest['last_day'], granularity='qh'))
    validation = read_validation_qh(report_path, manifest)

    hourly_path, hourly_manifest = _pinned(hourly, 'hourly', 'hourly')
    if hourly_manifest['last_day'] != manifest['last_day']:
        raise ExhibitError(f'I12: the hourly companion ends on {hourly_manifest["last_day"]}, the quarter-hour '
                           f'file on {manifest["last_day"]}')
    hourly_report_path = (paths.require_in_lane(hourly_report) if hourly_report is not None
                          else hourly_path.parent.parent / 'qa' / drv.report_name(hourly_manifest['last_day']))
    validation_hourly = read_validation_hourly(hourly_report_path, hourly_manifest)

    brief_path = paths.require_in_lane(brief if brief is not None else LANE_ROOT / 'forecast_value' / 'brief.md')
    if not brief_path.is_file():
        raise ExhibitError(f'I15: no brief at {paths.lane_relative(brief_path)}')
    brief_actual = _canon().sha256_file(brief_path)
    if brief_sha is not None and brief_actual != brief_sha:
        raise ExhibitError(f'I15: the brief hashes to {brief_actual[:12]}, the run was pinned to {brief_sha[:12]}')

    fonts = theme.register_fonts()
    if fonts.fallback and not allow_fallback:
        raise ExhibitError('I06: the IBM Plex faces are not installed, so this run would carry the mock caution. '
                           'A shipping pack is never computed on fallback fonts.')

    qh = gme_mgp.load_quarterhour(qh_path, expect_sha256=manifest['sha256'])
    hourly_frame = gme_mgp.load_hourly(hourly_path, expect_sha256=hourly_manifest['sha256'])
    counts = qh.groupby('zone').size()
    if counts.nunique() != 1:
        raise ExhibitError(f'I07: the zones do not share one row count: {counts.to_dict()}')
    firsts = qh.groupby('zone')['date_local'].min()
    if firsts.nunique() != 1:
        raise ExhibitError(f'I08: the zones do not share a first day: {firsts.to_dict()}')
    first_day = qh['date_local'].min().date().isoformat()
    last_day = qh['date_local'].max().date().isoformat()
    if first_day != manifest['first_day']:
        raise ExhibitError(f'I09: the frame starts at {first_day}, the manifest at {manifest["first_day"]}')
    if last_day != manifest['last_day']:
        raise ExhibitError(f'I10: the frame ends at {last_day}, the manifest at {manifest["last_day"]}')
    for tag, values in (('quarter-hour', qh['value']), ('hourly', hourly_frame['value'])):
        try:
            grid = dp.to_grid(values.to_numpy())
        except dp.DispatchError as exc:
            raise ExhibitError(f'I11: a {tag} price is off the grid ({exc})') from exc
        if not dp.on_file_grid(grid) or grid.min() < 0:
            raise ExhibitError(f'I11: a {tag} price is off the 1e-6 EUR/MWh grid or negative')
    census = qh.groupby('date_local')['periods_in_day'].first().value_counts()
    loaded = {str(int(k)): int(v) for k, v in sorted(census.items())}
    if loaded != dict(manifest['period_census']):
        raise ExhibitError(f'I13: the loaded period census {loaded} differs from the manifest {manifest["period_census"]}')
    n_loaded = qh['date_local'].nunique()
    if n_loaded <= BURN_IN:
        raise ExhibitError(f'I14: {n_loaded} delivery days leave no scored day after the {BURN_IN}-day burn-in')
    store = drv.store_census(store_dir if store_dir is not None
                             else paths.REPO_ROOT / 'applications' / 'data_raw' / 'gme')
    return {'qh_path': qh_path, 'manifest': manifest, 'validation': validation,
            'hourly_path': hourly_path, 'hourly_manifest': hourly_manifest,
            'validation_hourly': validation_hourly, 'brief_path': brief_path, 'brief_sha': brief_actual,
            'fonts': fonts, 'qh': qh, 'hourly': hourly_frame, 'store': store,
            'expected_last_day': str(expected_last_day)}


# ------------------------------------------------------------------ the price store
class ZoneStore:
    """One zone's delivery days in integers: per day the slot ids (hour_local x 4 + q - 1) in period
    order and the prices on the 1e-10 grid; per day and wall-clock slot the canonical price (the mean
    of the two copies of hour 2 on a 100-period day, exact on the grid) and whether the day has it."""

    def __init__(self, days: Sequence[date], slots: Sequence[np.ndarray], prices: Sequence[np.ndarray]):
        self.days = list(days)
        self.slots = [np.asarray(s, dtype=np.int64) for s in slots]
        self.prices = [np.asarray(p, dtype=np.int64) for p in prices]
        n = len(self.days)
        self.C = np.zeros((n, dp.N_SLOTS), dtype=np.int64)
        self.has = np.zeros((n, dp.N_SLOTS), dtype=bool)
        for i in range(n):
            sums, counts = dp.slot_table(self.slots[i], self.prices[i])
            if (sums % np.maximum(counts, 1) != 0).any():
                raise ExhibitError(f'F03: {self.days[i]} a mean of copies is not exact on the grid')
            self.C[i] = sums // np.maximum(counts, 1)
            self.has[i] = counts > 0

    def corrupted_from(self, t: int) -> 'ZoneStore':
        """Same store with every price from day t on replaced (causality probe, R-6). Those days are
        reversed in time and lifted by 0.07 EUR/MWh: that changes their ordering (a monotone change
        would leave every schedule as it was) and keeps them on the grid.
        """
        prices = [p if i < t else (p[::-1] + 7 * dp.FILE_STEP) for i, p in enumerate(self.prices)]
        return ZoneStore(self.days, self.slots, prices)


def zone_store(qh: pd.DataFrame, zone: str) -> ZoneStore:
    z = qh[qh['zone'] == zone].sort_values(['date_local', 'periodo'], kind='mergesort')
    days = z['date_local'].to_numpy()
    cuts = np.flatnonzero(days[1:] != days[:-1]) + 1
    slot_all = (z['hour_local'].to_numpy() * 4 + z['q'].to_numpy() - 1).astype(np.int64)
    price_all = dp.to_grid(z['value'].to_numpy())
    firsts = np.concatenate([[0], cuts])
    day_list = [pd.Timestamp(days[i]).date() for i in firsts]
    return ZoneStore(day_list, np.split(slot_all, cuts), np.split(price_all, cuts))


def forecast_slots(store: ZoneStore, i: int, name: str) -> Tuple[np.ndarray, Dict[str, int]]:
    """Forecast for target day i on the 96 wall-clock slots (int64), plus its fill record.

    lag1 / lag7: the slot of day i - L; a slot that day lacks (hour 2 of the 23-hour day) comes from
    i - 2L, i - 3L, ..., the latest earlier day under the same rule. mean28: over days i-28..i-1 that
    have the slot, sum S and count n, rounded half up as (2S + n) // (2n). Only days before i are
    read; only the slots the target has are required.
    """
    need = store.has[i]
    info = {'filled': 0, 'short': 0}
    if name in LAGS:
        L = LAGS[name]
        j = i - L
        if j < 0:
            raise ExhibitError(f'F01: {name} for {store.days[i]} has no source day')
        F = store.C[j].copy()
        missing = need & ~store.has[j]
        info['filled'] = int(missing.sum())
        while missing.any():
            j -= L
            if j < 0:
                raise ExhibitError(f'F01: {name} for {store.days[i]} finds no earlier day with slots '
                                   f'{np.flatnonzero(missing).tolist()}')
            take = missing & store.has[j]
            F[take] = store.C[j][take]
            missing &= ~take
        return F, info
    if name == 'mean28':
        if i < MEAN_WINDOW:
            raise ExhibitError(f'F02: mean28 for {store.days[i]} has fewer than {MEAN_WINDOW} prior days')
        win_c, win_h = store.C[i - MEAN_WINDOW:i], store.has[i - MEAN_WINDOW:i]
        if int(np.abs(win_c).max(initial=0)) > dp.LIMIT // (2 * MEAN_WINDOW + 2):      # 2S + n stays in int64
            raise ExhibitError(f'F03: mean28 for {store.days[i]}: a price too large for the exact accumulation')
        S = np.where(win_h, win_c, 0).sum(axis=0)
        n = win_h.sum(axis=0).astype(np.int64)
        if (need & (n == 0)).any():
            raise ExhibitError(f'F02: mean28 for {store.days[i]} has a slot no day of its window has')
        F = np.zeros(dp.N_SLOTS, dtype=np.int64)
        ok = n > 0
        F[ok] = (2 * S[ok] + n[ok]) // (2 * n[ok])
        info['short'] = int((need & (n < MEAN_WINDOW)).sum())
        return F, info
    if name == 'oracle':                                     # planted leak, the R-6 control
        return store.C[i].copy(), info
    raise ExhibitError(f'F00: unknown forecast {name!r}')


def forecast_periods(store: ZoneStore, i: int, name: str) -> Tuple[np.ndarray, Dict[str, int]]:
    """The forecast on target day i's own periods: a duplicated target hour takes the slot twice."""
    F, info = forecast_slots(store, i, name)
    return F[store.slots[i]], info


# ------------------------------------------------------------------ one zone, one duration
def evaluate(store: ZoneStore, scored: Sequence[int], k: int, *, curves: Mapping[str, Sequence[np.ndarray]],
             float_run: bool = False, keep: Sequence[int] = ()) -> Dict[str, Any]:
    """Ceiling and plans on the scored days, batched by day length. Arrays are in scored order.

    Returns exact J arrays (int64): 'ceiling_J' and per forecast f: f'{f}_planned_J',
    f'{f}_realised_J_idle', f'{f}_realised_J_action', f'{f}_cycled', f'{f}_tied', f'{f}_cd_ties'; the
    R-4 schedule audit; with float_run, per f the count of plans a float run schedules differently;
    `keep` (scored positions) keeps the schedules of those days.
    """
    n = len(scored)
    out: Dict[str, Any] = {'ceiling_J': np.zeros(n, dtype=np.int64), 'schedules': {}}
    for f in curves:
        for key in ('planned_J', 'realised_J_idle', 'realised_J_action', 'cd_ties'):
            out[f'{f}_{key}'] = np.zeros(n, dtype=np.int64)
        for key in ('cycled', 'tied'):
            out[f'{f}_{key}'] = np.zeros(n, dtype=bool)
        out[f'{f}_float_diff'] = 0
    audit = {'schedules': 0, 'bad': 0}
    lengths = np.array([store.prices[i].size for i in scored])
    for T in sorted(set(lengths.tolist())):
        pos = np.flatnonzero(lengths == T)
        P = np.stack([store.prices[scored[p]] for p in pos])
        ceiling = dp.solve_batch_int(P, k, ETA_NUM, ETA_DEN)
        out['ceiling_J'][pos] = ceiling['J']
        audit['schedules'] += 2 * len(pos)
        audit['bad'] += _audit(ceiling['schedule_idle'], k) + _audit(ceiling['schedule_action'], k)
        for p_i, p in enumerate(pos):
            if p in keep:
                out['schedules'][(p, 'ceiling')] = ceiling['schedule_idle'][p_i].copy()
        for f, curve in curves.items():
            F = np.stack([curve[p] for p in pos])
            plan = dp.plan_and_pay_batch_int(F, P, k, ETA_NUM, ETA_DEN)
            out[f'{f}_planned_J'][pos] = plan['planned_J']
            out[f'{f}_realised_J_idle'][pos] = plan['realised_J_idle']
            out[f'{f}_realised_J_action'][pos] = plan['realised_J_action']
            out[f'{f}_cycled'][pos] = plan['cycled']
            out[f'{f}_tied'][pos] = plan['tied']
            out[f'{f}_cd_ties'][pos] = plan['cd_ties_idle']
            audit['schedules'] += 2 * len(pos)
            audit['bad'] += _audit(plan['schedule_idle'], k) + _audit(plan['schedule_action'], k)
            rescored = dp.score_int(plan['schedule_idle'], F, ETA_NUM, ETA_DEN)
            audit['bad'] += int((plan['cycled'] & (rescored != plan['planned_J'])).sum())
            for p_i, p in enumerate(pos):
                if p in keep:
                    out['schedules'][(p, f)] = plan['schedule_idle'][p_i].copy()
            if float_run:
                fl = dp.solve_batch_float(F / dp.GRID, k, ETA)
                cycled_f = fl['J'] > 0
                sched_f = np.where(cycled_f[:, None], fl['schedule_idle'], 0)
                out[f'{f}_float_diff'] += int((sched_f != plan['schedule_idle']).any(axis=1).sum())
    out['audit'] = audit
    return out


def _audit(S: np.ndarray, k: int) -> int:
    """Schedules that break the one-cycle rules (R-4): counts, order, stock bounds."""
    nc, nd = (S == 1).sum(axis=1), (S == -1).sum(axis=1)
    stock = np.cumsum(S.astype(np.int64), axis=1)
    legal = (nc == nd) & ((nc == k) | (nc == 0)) & (stock.min(axis=1) >= 0) & (stock.max(axis=1) <= k)
    return int((~legal).sum())


def _floored(J: np.ndarray) -> np.ndarray:
    return np.maximum(J, 0)


def _share(num: Sequence[int], den: Sequence[int]) -> Optional[float]:
    """A ratio of exact integer sums (Python ints), or None when the ceiling sums to zero."""
    n, d = sum(int(v) for v in num), sum(int(v) for v in den)
    return (n / d) if d else None


# ------------------------------------------------------------------ pair statistics
def pair_stats(A_a, A_b, V_a, V_b, R_a, R_b) -> Dict[str, Any]:
    """Day by day for a pair of forecasts (a, b): exact error totals A, exact realised values V (idle
    rule), float daily RMSE R. The error winner has the lower error, the value winner the higher
    value; exact equality is a tie. Agreement day = the error winner is also the value winner. The
    share divides by the days on which both values and errors differ.
    """
    A_a, A_b = np.asarray(A_a, dtype=np.int64), np.asarray(A_b, dtype=np.int64)
    V_a, V_b = np.asarray(V_a, dtype=np.int64), np.asarray(V_b, dtype=np.int64)
    a_acc, b_acc = A_a < A_b, A_b < A_a
    a_earn, b_earn = V_a > V_b, V_b > V_a
    value_tie, error_tie = V_a == V_b, A_a == A_b
    differ = ~value_tie & ~error_tie
    agree = (a_acc & a_earn) | (b_acc & b_earn)
    quad = np.zeros(A_a.size, dtype=np.int64)               # 0 a tie; 1..4 the quadrants
    quad[a_acc & a_earn] = 1
    quad[a_acc & b_earn] = 2
    quad[b_acc & b_earn] = 3
    quad[b_acc & a_earn] = 4
    r_a, r_b = np.asarray(R_a, dtype=float), np.asarray(R_b, dtype=float)
    agree_rmse = ((r_a < r_b) & a_earn) | ((r_b < r_a) & b_earn)
    differ_rmse = ~value_tie & (r_a != r_b)
    n = A_a.size
    if not int((quad > 0).sum()) + int((~differ).sum()) == n:
        raise ReconciliationError('P01: the four quadrants and the tie days do not sum to the scored days')
    return {'a_more_accurate_days': int(a_acc.sum()), 'a_earns_more_days': int(a_earn.sum()),
            'tie_days': int(value_tie.sum()), 'error_tie_days': int(error_tie.sum()),
            'differ_days': int(differ.sum()), 'agreement_days': int(agree.sum()),
            'agreement_share': (int(agree.sum()) / int(differ.sum())) if differ.any() else None,
            'agreement_share_all_days': int(agree.sum()) / n if n else None,
            'agreement_share_rmse': (int(agree_rmse.sum()) / int(differ_rmse.sum())) if differ_rmse.any() else None,
            'quadrants': [int((quad == q).sum()) for q in (1, 2, 3, 4)],
            'quad': quad, 'agree': agree, 'differ': differ}


def three_way(A: Mapping[str, np.ndarray], V: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """Days with a unique lowest-error forecast and a unique highest earner; the share where they coincide."""
    a = np.stack([np.asarray(A[f], dtype=np.int64) for f in FORECASTS])
    v = np.stack([np.asarray(V[f], dtype=np.int64) for f in FORECASTS])
    a_min, v_max = a.min(axis=0), v.max(axis=0)
    unique = ((a == a_min).sum(axis=0) == 1) & ((v == v_max).sum(axis=0) == 1)
    same = unique & (a.argmin(axis=0) == v.argmax(axis=0))
    return {'unique_days': int(unique.sum()), 'agreement_days': int(same.sum()),
            'share': (int(same.sum()) / int(unique.sum())) if unique.any() else None}


# ------------------------------------------------------------------ framework calls
def _clean(value: Any) -> Any:
    """JSON-native: numpy scalars unwrapped, tuples to lists, a non-finite float to None."""
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if hasattr(value, 'item') and getattr(value, 'shape', None) == ():
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _finite_or_none(v) -> Optional[float]:
    return float(v) if v is not None and np.isfinite(v) else None


def mean_interval(x: np.ndarray, series: str, seed: int, reps: int, calls: List[dict]) -> Tuple[Optional[float], Optional[float], float]:
    """Stationary-bootstrap percentile interval on a daily mean, block length from the series itself."""
    bl = float(trade.block_length_floored(x))
    calls.append({'fn': 'block_length_floored', 'params': {}, 'series': series, 'returns': _clean(bl)})
    lo, hi = inference.stationary_bootstrap_ci(x, stat_fn=None, reps=reps, ci=CI_LEVEL, block_size=bl, seed=seed)
    calls.append({'fn': 'stationary_bootstrap_ci', 'series': series,
                  'params': {'stat_fn': 'mean', 'reps': reps, 'ci': repr(CI_LEVEL), 'block_size': repr(bl),
                             'seed': seed}, 'returns': _clean([lo, hi])})
    return _finite_or_none(lo), _finite_or_none(hi), bl


def ratio_interval(num: np.ndarray, den: np.ndarray, series: str, seed: int, reps: int,
                   calls: List[dict]) -> Dict[str, Any]:
    """Interval on a ratio of sums over days: day indices resampled, block_size passed explicitly from
    block_length_floored on the ratio's linearised series.
    """
    ratio = float(num.sum() / den.sum())
    z = (num - ratio * den) / den.mean()
    bl = float(trade.block_length_floored(z))
    if not bl >= 1.0:
        raise ReconciliationError(f'B01: the block length of {series} is {bl!r}')
    calls.append({'fn': 'block_length_floored', 'params': {}, 'series': f'{series}_linearised',
                  'returns': _clean(bl)})
    idx = np.arange(num.size, dtype=float)

    def stat(ix):
        i = np.asarray(ix).astype(np.int64).ravel()
        return float(num[i].sum() / den[i].sum())

    return {'ratio': ratio, 'z': z, 'block': bl, 'index': idx, 'stat': stat}


def moment_check(x: np.ndarray, series: str, calls: List[dict]) -> Dict[str, Any]:
    """moment_validity on the demeaned series, with the Student-t df fitted upstream on the same series;
    framework defaults otherwise.
    """
    from scipy import stats as sp_stats
    xd = np.asarray(x, dtype=float) - float(np.mean(x))
    df_point = float(sp_stats.t.fit(xd)[0])
    res = inference.moment_validity(xd, df_point)
    calls.append({'fn': 't.fit', 'params': {'library': 'scipy.stats'}, 'series': f'{series}_demeaned',
                  'returns': _clean(df_point)})
    calls.append({'fn': 'moment_validity', 'params': {'df_point': repr(df_point), 'defaults': 'framework'},
                  'series': f'{series}_demeaned', 'returns': _clean(dict(res))})
    delic = 'bootstrap_mean_ci' in (res.get('delicensed') or [])
    verdict = ('not assessed' if res.get('df_ci') is None else 'delicensed' if delic else 'licensed')
    lo, hi = (res['df_ci'] if res.get('df_ci') is not None else (None, None))
    return {'nu': df_point if np.isfinite(df_point) else None, 'lo': _finite_or_none(lo), 'hi': _finite_or_none(hi),
            'verdict': verdict, 'delicensed': bool(delic), 'mean_exists': res.get('mean_exists'),
            'variance_exists': res.get('variance_exists')}


# ------------------------------------------------------------------ compute
def _day_label(d: date) -> str:
    return f'{d.day} {MONTHS[d.month - 1]} {d.year}'


def _winner(totals: Mapping[str, int], *, lowest: bool) -> Optional[str]:
    """Unique argmin (lowest) or argmax of exact totals; None on a tie."""
    best = min(totals.values()) if lowest else max(totals.values())
    names = [f for f in FORECASTS if totals[f] == best]
    return names[0] if len(names) == 1 else None


def _ranking(totals: Mapping[str, int], *, lowest: bool) -> str:
    ordered = sorted(FORECASTS, key=lambda f: (totals[f] if lowest else -totals[f], FORECASTS.index(f)))
    return ','.join(ordered)


def _branch(ew: Optional[str], vw: Optional[str], vw_other: Optional[str]) -> str:
    if ew is None or vw is None or vw_other is None:
        raise ReconciliationError('W01: an exact tie for the error winner or the value winner: no '
                                  'branch covers it.')
    if vw != vw_other:
        return 'N'
    return 'A' if vw == ew else 'R'


def compute(qh: pd.DataFrame, *, hourly: Optional[pd.DataFrame] = None, zones: Sequence[str] = gme_mgp.ZONES,
            hero: str = HERO_ZONE, durations: Sequence[int] = DURATIONS, seed: int, reps: int = REPS,
            milp_days: int = MILP_DAYS, probe_days: int = PROBE_DAYS,
            p2_targets: Optional[Mapping[str, Any]] = P2_TARGETS) -> Dict[str, Any]:
    """All statistics, with R-1 to R-6 enforced.

    p2_targets=None skips R-1 and R-2 (fixtures only: the targets hold on the real window alone);
    main() refuses a pack whose gate list isn't exactly R-1 to R-7.
    """
    if hero not in zones or HERO_K not in durations:
        raise ExhibitError('C01: the hero zone and the 2-hour battery must be computed')
    stores = {z: zone_store(qh, z) for z in zones}
    days = stores[hero].days
    for z in zones:
        if stores[z].days != days:
            raise ExhibitError(f'C02: zone {z} does not share the hero zone days')
    scored = list(range(BURN_IN, len(days)))
    n = len(scored)
    scored_days = [days[i] for i in scored]
    gates: List[Dict[str, Any]] = []
    calls: List[Dict[str, Any]] = []

    # forecasts (integers) for every zone, on each scored day's own periods
    curves: Dict[str, Dict[str, List[np.ndarray]]] = {}
    fill = {f: {'slots': 0, 'days': 0} for f in FORECASTS}
    for z in zones:
        curves[z] = {f: [] for f in FORECASTS}
        for i in scored:
            for f in FORECASTS:
                F, info = forecast_periods(stores[z], i, f)
                curves[z][f].append(F)
                if z == hero:
                    moved = info['filled'] if f in LAGS else info['short']
                    fill[f]['slots'] += moved
                    fill[f]['days'] += int(moved > 0)

    # errors (independent of the battery)
    errors: Dict[str, Dict[str, Any]] = {}
    slots_per_day = np.array([stores[hero].prices[i].size for i in scored], dtype=np.int64)
    if max(int(np.abs(stores[z].C).max(initial=0)) for z in zones) > dp.LIMIT // 256:   # a day's error sum
        raise ExhibitError('F03: a price too large for the exact daily error sum')         # (<= 100 slots) in int64
    for z in zones:
        errors[z] = {}
        for f in FORECASTS:
            A = np.array([int(np.abs(curves[z][f][p] - stores[z].prices[i]).sum()) for p, i in enumerate(scored)],
                         dtype=np.int64)
            sq = np.array([float(np.square((curves[z][f][p] - stores[z].prices[i]) / dp.GRID).sum())
                           for p, i in enumerate(scored)])
            errors[z][f] = {'A': A, 'sq': sq,
                            'mae': sum(int(a) for a in A) / (int(slots_per_day.sum()) * dp.GRID),
                            'rmse': math.sqrt(math.fsum(sq) / int(slots_per_day.sum())),
                            'daily_mae': A / (slots_per_day * dp.GRID),
                            'daily_rmse': np.sqrt(sq / slots_per_day)}

    # example days are picked on the headline zone at k = 8 after the first pass; keep all
    results: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for z in zones:
        results[z] = {}
        for k in durations:
            results[z][k] = evaluate(stores[z], scored, k, curves=curves[z], float_run=(z == hero),
                                     keep=range(n) if (z == hero and k == HERO_K) else ())

    # --- the gates on the whole computation
    audit_bad = sum(results[z][k]['audit']['bad'] for z in zones for k in durations)
    audit_n = sum(results[z][k]['audit']['schedules'] for z in zones for k in durations)
    gates.append({'id': 'R-4', 'name': 'schedule_rescore', 'observed': audit_bad, 'target': 0, 'tol': 'exact',
                  'schedules_checked': audit_n, 'passed': audit_bad == 0})
    violations = 0
    for z in zones:
        for k in durations:
            r = results[z][k]
            for f in FORECASTS:
                for rule in dp.TIES:
                    violations += len(dp.ceiling_violations(r['ceiling_J'], r[f'{f}_realised_J_{rule}']))
    gates.append({'id': 'R-5', 'name': 'ceiling_bounds_every_plan', 'observed': violations, 'target': 0,
                  'tol': 'exact', 'plans_checked': len(zones) * len(durations) * len(FORECASTS) * 2 * n,
                  'passed': violations == 0})
    gates.append(gate_r3(stores[hero], scored, results[hero], curves[hero], durations, seed=seed, milp_days=milp_days))
    gates.append(gate_r6(stores[hero], scored, durations, seed=seed, probe_days=probe_days))
    if p2_targets is not None:
        if hourly is None:
            raise ExhibitError('C03: the P2 gates need the hourly companion')
        gates.extend(gate_r1(hourly, p2_targets['r1']))
        gates.append(gate_r2(qh, hourly, p2_targets['r2']))
    failed = [g for g in gates if not g['passed']]
    if failed:
        raise ReconciliationError('R: a reconciliation gate failed, so no pack is written:\n  ' + '\n  '.join(
            f'{g["id"]} {g["name"]}: observed {g["observed"]!r}, target {g["target"]!r}' for g in failed))

    # --- statistics, per zone and duration
    zone_table: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for z in zones:
        zone_table[z] = {}
        for k in durations:
            zone_table[z][f'{HOURS[k]}h'] = zone_cell(results[z][k], errors[z], k)
    reversal_count = sum(1 for z in zones for k in durations if zone_table[z][f'{HOURS[k]}h']['branch'] == 'R')

    hero_res = {k: results[hero][k] for k in durations}
    stats = hero_statistics(hero_res, errors[hero], scored_days, slots_per_day, seed=seed, reps=reps, calls=calls)
    s13 = [p for p, d in enumerate(scored_days) if d.isoformat() <= SCRATCH_END]
    stats['s13'] = (window_statistics(hero_res, errors[hero], s13, scored_days, slots_per_day)
                    if len(s13) > 1 else None)
    sens = [p for p, d in enumerate(scored_days) if d.isoformat() not in SENSITIVITY_DAYS]
    r8 = hero_res[HERO_K]
    stats['sensitivity'] = {'n_days': len(sens), 'dropped': [d for d in SENSITIVITY_DAYS
                                                             if d in {x.isoformat() for x in scored_days}],
                            'shares': {f: _share(r8[f'{f}_realised_J_idle'][sens], _floored(r8['ceiling_J'][sens]))
                                       for f in FORECASTS}}
    stats['float_run'] = {k: {f: hero_res[k][f'{f}_float_diff'] for f in FORECASTS} for k in durations}
    stats['float_run_plans'] = len(durations) * len(FORECASTS) * n
    stats['feas_gap_2h'] = feasibility_gap(stores[hero], scored, r8['ceiling_J'])
    stats['examples'] = example_days(stores[hero], scored, r8, curves[hero], stats)
    # example day, slot biases and revenue aggregates; G-3 joins the gates
    stats['ex3'] = ex3_day(stores[hero], scored, r8, curves[hero], errors[hero])
    stats['slot_bias'] = slot_biases(stores[hero], scored, r8, curves[hero])
    stats['revenue'] = revenue_statistics(r8, stats)

    out = {'n_days': n, 'n_loaded': len(days), 'scored_days': scored_days, 'slots_per_day': slots_per_day,
           'fill': fill, 'stats': stats, 'zone_table': zone_table, 'reversal_count': reversal_count,
           'gates': gates, 'calls': calls, 'zones': list(zones), 'durations': list(durations),
           'results_hero': hero_res, 'errors_hero': errors[hero], 'reps': reps, 'seed': seed,
           'p2_gates': p2_targets is not None}
    return out


def zone_cell(r: Mapping[str, Any], err: Mapping[str, Any], k: int) -> Dict[str, Any]:
    """One zone-duration cell of the zone table: shares under both rules, winners, branch, pair share."""
    ceil = _floored(r['ceiling_J'])
    shares = {f: _share(r[f'{f}_realised_J_idle'], ceil) for f in FORECASTS}
    shares_action = {f: _share(r[f'{f}_realised_J_action'], ceil) for f in FORECASTS}
    A_tot = {f: sum(int(a) for a in err[f]['A']) for f in FORECASTS}
    V_tot = {f: sum(int(v) for v in r[f'{f}_realised_J_idle']) for f in FORECASTS}
    V_act = {f: sum(int(v) for v in r[f'{f}_realised_J_action']) for f in FORECASTS}
    ew = _winner(A_tot, lowest=True)
    vw, vw_other = _winner(V_tot, lowest=False), _winner(V_act, lowest=False)
    branch = _branch(ew, vw, vw_other)
    pair = pair_stats(err['lag1']['A'], err['mean28']['A'], r['lag1_realised_J_idle'], r['mean28_realised_J_idle'],
                      err['lag1']['daily_rmse'], err['mean28']['daily_rmse'])
    cell = {'k': k, 'n_days': int(ceil.size), 'pf_per_day': sum(int(c) for c in ceil) / UNIT[k] / ceil.size,
            'pf_zero_days': int((ceil == 0).sum()), 'error_winner': ew, 'value_winner': vw,
            'value_winner_action': vw_other, 'branch': branch,
            'pair_agreement_share': pair['agreement_share']}
    for f in FORECASTS:
        cell[f'{f}_share'] = shares[f]
        cell[f'{f}_share_action'] = shares_action[f]
        cell[f'{f}_loss_days'] = int((r[f'{f}_cycled'] & (r[f'{f}_realised_J_idle'] < 0)).sum())
        cell[f'{f}_skipped_days'] = int((~r[f'{f}_cycled']).sum())
        cell[f'{f}_mae'] = err[f]['mae']
    if {ew, vw} != {'lag1', 'mean28'} and ew != vw:
        p2 = pair_stats(err[ew]['A'], err[vw]['A'], r[f'{ew}_realised_J_idle'], r[f'{vw}_realised_J_idle'],
                        err[ew]['daily_rmse'], err[vw]['daily_rmse'])
        cell['pair2'] = f'{ew},{vw}'
        cell['pair2_agreement_share'] = p2['agreement_share']
    return cell


def hero_statistics(res: Mapping[int, Any], err: Mapping[str, Any], scored_days: Sequence[date],
                    slots_per_day: np.ndarray, *, seed: int, reps: int, calls: List[dict]) -> Dict[str, Any]:
    r = res[HERO_K]
    unit = UNIT[HERO_K]
    ceil = _floored(r['ceiling_J'])
    n = ceil.size
    s: Dict[str, Any] = {}
    s['pf_total'] = sum(int(c) for c in ceil) / unit
    s['pf_per_day'] = s['pf_total'] / n
    s['pf_zero_days'] = int((ceil == 0).sum())
    for f in FORECASTS:
        s[f'{f}_share'] = _share(r[f'{f}_realised_J_idle'], ceil)
        s[f'{f}_share_action'] = _share(r[f'{f}_realised_J_action'], ceil)
        s[f'{f}_loss_days'] = int((r[f'{f}_cycled'] & (r[f'{f}_realised_J_idle'] < 0)).sum())
        s[f'{f}_skipped_days'] = int((~r[f'{f}_cycled']).sum())
        s[f'{f}_tied_days'] = int(r[f'{f}_tied'].sum())
        s[f'{f}_cd_ties'] = int(r[f'{f}_cd_ties'].sum())
        s[f'{f}_mae'] = err[f]['mae']
        s[f'{f}_rmse'] = err[f]['rmse']
    A_tot = {f: sum(int(a) for a in err[f]['A']) for f in FORECASTS}
    V_tot = {f: sum(int(v) for v in r[f'{f}_realised_J_idle']) for f in FORECASTS}
    V_act = {f: sum(int(v) for v in r[f'{f}_realised_J_action']) for f in FORECASTS}
    s['A_tot'], s['V_tot'], s['V_act'] = A_tot, V_tot, V_act
    s['mean28_mae_vs_lag1_pct'] = (A_tot['mean28'] / A_tot['lag1'] - 1) if A_tot['lag1'] else None
    s['rank_by_error'] = _ranking(A_tot, lowest=True)
    s['rank_by_value'] = _ranking(V_tot, lowest=False)
    s['rank_by_value_action'] = _ranking(V_act, lowest=False)
    ew, vw, vw_other = _winner(A_tot, lowest=True), _winner(V_tot, lowest=False), _winner(V_act, lowest=False)
    s['error_winner'], s['value_winner'], s['value_winner_action'] = ew, vw, vw_other
    s['branch'] = _branch(ew, vw, vw_other)
    s['err_pct'] = (A_tot[vw] / A_tot[ew] - 1) if A_tot[ew] else None
    lag1 = [s['lag1_share'], s['lag1_share_action']]
    s['tie_band_lo'], s['tie_band_hi'] = (min(lag1), max(lag1)) if None not in lag1 else (None, None)
    s['n_days'] = n

    # day-level pair statistics
    s['pair'] = pair_stats(err['lag1']['A'], err['mean28']['A'], r['lag1_realised_J_idle'],
                           r['mean28_realised_J_idle'], err['lag1']['daily_rmse'], err['mean28']['daily_rmse'])
    s['pair2'] = None
    if {ew, vw} != {'lag1', 'mean28'} and ew != vw:
        s['pair2'] = {'a': ew, 'b': vw, **pair_stats(err[ew]['A'], err[vw]['A'], r[f'{ew}_realised_J_idle'],
                                                      r[f'{vw}_realised_J_idle'], err[ew]['daily_rmse'],
                                                      err[vw]['daily_rmse'])}
    s['three_way'] = three_way({f: err[f]['A'] for f in FORECASTS},
                               {f: r[f'{f}_realised_J_idle'] for f in FORECASTS})

    # daily series behind the intervals, in EUR/MWh of capacity a day (and EUR/MWh for errors)
    real = {f: r[f'{f}_realised_J_idle'] / unit for f in FORECASTS}
    ceil_v = ceil / unit
    s['series'] = {'gap': ceil_v - real['lag1'], 'value_diff': real['mean28'] - real['lag1'],
                   'mae_diff': err['lag1']['daily_mae'] - err['mean28']['daily_mae']}
    s['gap_mean'] = float(np.mean(s['series']['gap']))
    s['diff_mean28_minus_lag1'] = float(np.mean(s['series']['value_diff']))
    s['diff_mae_lag1_minus_mean28'] = float(np.mean(s['series']['mae_diff']))

    # moment check before any interval
    share_ratio = ratio_interval(real['lag1'], ceil_v, 'lag1_share', seed, reps, calls)
    s['series']['share_z'] = share_ratio['z']
    s['moments'] = {name: moment_check(s['series'][name], name, calls) for name in MOMENT_SERIES}
    for name, m in s['moments'].items():
        if m['verdict'] != 'not assessed' and m['mean_exists'] != 'yes':
            raise ReconciliationError(f'M01: the {name} series has no licensed mean ({m["mean_exists"]}); no '
                                      f'caution covers it.')
    s['gap_ci'] = mean_interval(s['series']['gap'], 'gap', seed, reps, calls)
    s['value_diff_ci'] = mean_interval(s['series']['value_diff'], 'value_diff', seed, reps, calls)
    s['mae_diff_ci'] = mean_interval(s['series']['mae_diff'], 'mae_diff', seed, reps, calls)
    se = trade.stationary_bootstrap_se(share_ratio['index'], stat_fn=share_ratio['stat'], reps=reps,
                                       block_size=share_ratio['block'], seed=seed)
    calls.append({'fn': 'stationary_bootstrap_se', 'series': 'lag1_share_day_index',
                  'params': {'stat_fn': 'ratio of sums', 'reps': reps, 'block_size': repr(share_ratio['block']),
                             'seed': seed}, 'returns': _clean(dict(se))})
    s['share_se'] = float(se['se']) if se.get('valid') and np.isfinite(se['se']) else None

    # the agreement intervals, for every pair a caption line can use
    for key in ('pair', 'pair2'):
        p = s[key]
        if p is None:
            continue
        agree, differ = p['agree'].astype(float), p['differ'].astype(float)
        if differ.sum() > 0:
            ri = ratio_interval(agree, differ, f'{key}_agreement', seed, reps, calls)
            lo, hi = inference.stationary_bootstrap_ci(ri['index'], stat_fn=ri['stat'], reps=reps, ci=CI_LEVEL,
                                                       block_size=ri['block'], seed=seed)
            calls.append({'fn': 'stationary_bootstrap_ci', 'series': f'{key}_agreement_day_index',
                          'params': {'stat_fn': 'ratio of sums', 'reps': reps, 'ci': repr(CI_LEVEL),
                                     'block_size': repr(ri['block']), 'seed': seed}, 'returns': _clean([lo, hi])})
            w_lo, w_hi = inference.wilson_interval(p['agreement_days'], p['differ_days'], alpha=1 - CI_LEVEL)
            calls.append({'fn': 'wilson_interval', 'series': f'{key}_agreement',
                          'params': {'k': p['agreement_days'], 'n': p['differ_days'], 'alpha': repr(1 - CI_LEVEL)},
                          'returns': _clean([w_lo, w_hi])})
            p['boot'] = (_finite_or_none(lo), _finite_or_none(hi))
            p['wilson'] = (_finite_or_none(w_lo), _finite_or_none(w_hi))
        else:
            p['boot'], p['wilson'] = (None, None), (None, None)

    # months (the table from the first month that starts on or after the first scored day)
    labels = [f'{d.year:04d}-{d.month:02d}' for d in scored_days]
    months = sorted(set(labels))
    every_month = np.array([months.index(lb) for lb in labels], dtype=np.int64)
    first = scored_days[0]
    s['monthly_table_from'] = (labels[0] if first.day == 1 else
                               next((m for m in months if m > labels[0]), labels[0]))
    # month arrays start in Nov 2025; a day before that gets index -1 and stays in every total
    # (count in n_days_before_monthly_table)
    s['month_labels'] = [m for m in months if m >= s['monthly_table_from']]
    s['month_index'] = np.array([s['month_labels'].index(lb) if lb in s['month_labels'] else -1 for lb in labels],
                                dtype=np.int64)
    by_month = {}
    for m_i, m in enumerate(months):
        sel = every_month == m_i
        by_month[m] = {'n_days': int(sel.sum()), 'pf_per_day': sum(int(c) for c in ceil[sel]) / unit / int(sel.sum()),
                       **{f: _share(r[f'{f}_realised_J_idle'][sel], ceil[sel]) for f in FORECASTS}}
    s['by_month'] = by_month
    table = [m for m in months if m >= s['monthly_table_from'] and by_month[m]['pf_per_day'] > 0]
    s['n_months'] = len(table)
    s['mean28_beats_lag1_months'] = sum(1 for m in table if (by_month[m]['mean28'] or 0) > (by_month[m]['lag1'] or 0))
    s['n_days_before_monthly_table'] = sum(by_month[m]['n_days'] for m in months if m < s['monthly_table_from'])

    # the 4-hour and 8-hour rows
    s['durations'] = {}
    for k in res:
        if k == HERO_K:
            continue
        rk = res[k]
        ck = _floored(rk['ceiling_J'])
        row = {'pf_per_day': sum(int(c) for c in ck) / UNIT[k] / n, 'pf_zero_days': int((ck == 0).sum())}
        for f in FORECASTS:
            row[f'{f}_share'] = _share(rk[f'{f}_realised_J_idle'], ck)
            row[f'{f}_share_action'] = _share(rk[f'{f}_realised_J_action'], ck)
            row[f'{f}_loss_days'] = int((rk[f'{f}_cycled'] & (rk[f'{f}_realised_J_idle'] < 0)).sum())
            row[f'{f}_skipped_days'] = int((~rk[f'{f}_cycled']).sum())
        row['pair_agreement_share'] = pair_stats(err['lag1']['A'], err['mean28']['A'], rk['lag1_realised_J_idle'],
                                                 rk['mean28_realised_J_idle'], err['lag1']['daily_rmse'],
                                                 err['mean28']['daily_rmse'])['agreement_share']
        s['durations'][k] = row
    return s


def window_statistics(res: Mapping[int, Any], err: Mapping[str, Any], sel: Sequence[int],
                      scored_days: Sequence[date], slots_per_day: np.ndarray) -> Dict[str, Any]:
    """Headline statistics on the scored days to 2026-08-26 (the first exploratory window). Only a
    comparison with that first run, never a source for any other number.
    """
    sel = np.asarray(sel, dtype=np.int64)
    r = res[HERO_K]
    ceil = _floored(r['ceiling_J'][sel])
    n_slots = int(slots_per_day[sel].sum())
    out: Dict[str, Any] = {'n_days': int(sel.size), 'last_day': scored_days[int(sel[-1])].isoformat(),
                           'pf_per_day': sum(int(c) for c in ceil) / UNIT[HERO_K] / sel.size}
    A_tot = {}
    for f in FORECASTS:
        out[f'{f}_share'] = _share(r[f'{f}_realised_J_idle'][sel], ceil)
        out[f'{f}_share_action'] = _share(r[f'{f}_realised_J_action'][sel], ceil)
        out[f'{f}_loss_days'] = int((r[f'{f}_cycled'][sel] & (r[f'{f}_realised_J_idle'][sel] < 0)).sum())
        A_tot[f] = sum(int(a) for a in err[f]['A'][sel])
        out[f'{f}_mae'] = A_tot[f] / (n_slots * dp.GRID)
    out['mean28_mae_vs_lag1_pct'] = (A_tot['mean28'] / A_tot['lag1'] - 1) if A_tot['lag1'] else None
    lag1 = [out['lag1_share'], out['lag1_share_action']]
    out['tie_band_lo'], out['tie_band_hi'] = (min(lag1), max(lag1)) if None not in lag1 else (None, None)
    p = pair_stats(err['lag1']['A'][sel], err['mean28']['A'][sel], r['lag1_realised_J_idle'][sel],
                   r['mean28_realised_J_idle'][sel], err['lag1']['daily_rmse'][sel], err['mean28']['daily_rmse'][sel])
    m = sel.size
    out['pair_lag1_more_accurate_share'] = p['a_more_accurate_days'] / m
    out['pair_lag1_earns_more_share'] = p['a_earns_more_days'] / m
    out['pair_tie_share'] = p['tie_days'] / m
    out['pair_agreement_share'] = p['agreement_share']
    out['pair_agreement_share_all_days'] = p['agreement_share_all_days']
    tw = three_way({f: err[f]['A'][sel] for f in FORECASTS}, {f: r[f'{f}_realised_J_idle'][sel] for f in FORECASTS})
    out['three_way_agreement_share'] = tw['share']
    out['three_way_agreement_share_all_days'] = tw['agreement_days'] / m
    labels = [f'{scored_days[int(i)].year:04d}-{scored_days[int(i)].month:02d}' for i in sel]
    months = [mm for mm in sorted(set(labels)) if mm >= '2025-11']
    beats = 0
    for mm in months:
        idx = np.array([j for j, lb in zip(sel, labels) if lb == mm], dtype=np.int64)
        c = _floored(r['ceiling_J'][idx])
        s_l = _share(r['lag1_realised_J_idle'][idx], c) or 0.0
        s_m = _share(r['mean28_realised_J_idle'][idx], c) or 0.0
        beats += int(s_m > s_l)
    out['mean28_beats_lag1_months'], out['n_months'] = beats, len(months)
    for k in res:
        if k == HERO_K:
            continue
        rk = res[k]
        ck = _floored(rk['ceiling_J'][sel])
        for f in FORECASTS:
            out[f'{f}_share{SUFFIX[k]}'] = _share(rk[f'{f}_realised_J_idle'][sel], ck)
        out[f'pf_zero_days{SUFFIX[k]}'] = int((ck == 0).sum())
        out[f'pair_agreement_share_all_days{SUFFIX[k]}'] = pair_stats(
            err['lag1']['A'][sel], err['mean28']['A'][sel], rk['lag1_realised_J_idle'][sel],
            rk['mean28_realised_J_idle'][sel], err['lag1']['daily_rmse'][sel],
            err['mean28']['daily_rmse'][sel])['agreement_share_all_days']
    return out


def feasibility_gap(store: ZoneStore, scored: Sequence[int], ceiling_J: np.ndarray) -> Optional[float]:
    """1 - sum of the floored ceiling / sum of the unordered top-k / bottom-k proxy, headline zone, k = 8."""
    proxy = sum(dp.unordered_proxy_int(store.prices[i], HERO_K, ETA_NUM, ETA_DEN) for i in scored)
    ceil = sum(int(c) for c in _floored(ceiling_J))
    return (1 - ceil / proxy) if proxy else None


def example_days(store: ZoneStore, scored: Sequence[int], r: Mapping[str, Any], curves, stats) -> Dict[str, Any]:
    """The day whose lag1 daily share is nearest the median daily share, and the day with the largest
    value difference (mean28 minus lag1); ties go to the earliest.
    """
    ceil = _floored(r['ceiling_J'])
    pos = np.flatnonzero(ceil > 0)
    share = r['lag1_realised_J_idle'][pos] / ceil[pos]
    med = float(np.median(share))
    ex1 = int(pos[int(np.argmin(np.abs(share - med)))])
    diff = r['mean28_realised_J_idle'] - r['lag1_realised_J_idle']
    ex2 = int(np.argmax(diff))
    out = {}
    for tag, p in (('ex1', ex1), ('ex2', ex2)):
        i = scored[p]
        out[tag] = {'pos': p, 'day': store.days[i].isoformat(), 'slots': store.slots[i],
                    'prices': store.prices[i] / dp.GRID,
                    'curves': {f: curves[f][p] / dp.GRID for f in FORECASTS},
                    'schedules': {name: r['schedules'][(p, name)] for name in ('ceiling',) + FORECASTS}}
    return out


# ------------------------------------------------------------------ example day and revenue aggregates
def _weekday_label(d: date) -> str:
    return f'{WEEKDAYS[d.weekday()]} {d.day} {MONTHS[d.month - 1]} {d.year}'


def _slot_label(slot: int) -> str:
    return f'{slot // 4:02d}:{(slot % 4) * 15:02d}'


def ex3_candidates(r: Mapping[str, Any], err: Mapping[str, Any]) -> Dict[str, Any]:
    """Example-day rule on every scored day, in exact integers: (a) 2 x A(lag1) <= A(mean28) (same
    slots, so the MAE ratio is the error-sum ratio); (b) mean28's realised J above lag1's under both
    tie rules; (c) lag1's forecast optimum untied. Qualifying days sorted by realised gap, largest
    first, ties to the earliest.
    """
    A1, A28 = np.asarray(err['lag1']['A'], dtype=np.int64), np.asarray(err['mean28']['A'], dtype=np.int64)
    cond_a = 2 * A1 <= A28
    cond_b = ((r['mean28_realised_J_idle'] > r['lag1_realised_J_idle'])
              & (r['mean28_realised_J_action'] > r['lag1_realised_J_action']))
    cond_c = ~np.asarray(r['lag1_tied'], dtype=bool)
    gap = r['mean28_realised_J_idle'] - r['lag1_realised_J_idle']
    qualifying = np.flatnonzero(cond_a & cond_b & cond_c).tolist()
    order = sorted(qualifying, key=lambda p: (-int(gap[p]), p))
    return {'cond_a': cond_a, 'cond_b': cond_b, 'cond_c': cond_c, 'gap': gap, 'order': order}


def ex3_highlight(schedule_lag1, prices, mean28_max_buy: Optional[int]) -> np.ndarray:
    """Persistence's buys priced above the 28-day plan's dearest buy (exact, on the integer grid)."""
    s, P = np.asarray(schedule_lag1), np.asarray(prices)
    if mean28_max_buy is None:
        return np.zeros(P.size, dtype=bool)
    return (s == 1) & (P > mean28_max_buy)


def ex3_dip_licence(forecast_lag1, prices, highlight) -> bool:
    """The dip line is drawn only when persistence's forecast is below the actual price at every
    highlighted quarter-hour (and there is at least one).
    """
    h = np.asarray(highlight, dtype=bool)
    return bool(h.any() and (np.asarray(forecast_lag1)[h] < np.asarray(prices)[h]).all())


def ex3_day(store: ZoneStore, scored: Sequence[int], r: Mapping[str, Any], curves, err) -> Optional[Dict[str, Any]]:
    """The example day for the price panel, or None when no scored day qualifies."""
    cand = ex3_candidates(r, err)
    order = cand['order']
    if not order:
        return None
    p = order[0]
    i = scored[p]
    unit = UNIT[HERO_K]
    P = store.prices[i]
    F1, F28 = curves['lag1'][p], curves['mean28'][p]
    sched = {name: r['schedules'][(p, name)] for name in ('ceiling', 'lag1', 'mean28')}

    def max_buy(s: np.ndarray) -> Optional[int]:
        buys = s == 1
        return int(P[buys].max()) if buys.any() else None

    mb1, mb28 = max_buy(sched['lag1']), max_buy(sched['mean28'])
    # quarter-hour of persistence's dearest buy (argmax takes the first maximum, so the earliest on a tie)
    # and persistence's forecast there, exact on the integer grid
    buys1 = np.flatnonzero(sched['lag1'] == 1)
    j1 = int(buys1[np.argmax(P[buys1])]) if buys1.size else None
    highlight = ex3_highlight(sched['lag1'], P, mb28)
    dip = ex3_dip_licence(F1, P, highlight)
    # the range: per wall-clock slot, the 10th and 90th percentiles over the mean28 window days that have it
    win_c, win_h = store.C[i - MEAN_WINDOW:i], store.has[i - MEAN_WINDOW:i]
    lo_slot = np.full(dp.N_SLOTS, np.nan)
    hi_slot = np.full(dp.N_SLOTS, np.nan)
    for slot in range(dp.N_SLOTS):
        values = win_c[win_h[:, slot], slot] / dp.GRID
        if values.size:
            lo_slot[slot], hi_slot[slot] = np.percentile(values, EX3_BAND, method='linear')
    slots = store.slots[i]
    band_lo, band_hi = lo_slot[slots], hi_slot[slots]
    if not (np.isfinite(band_lo).all() and np.isfinite(band_hi).all()):
        raise ExhibitError(f'F04: the ex3 range of {store.days[i]} has a slot no window day has')
    n_slots = P.size
    nxt = order[1] if len(order) > 1 else None
    n_at_max = sum(1 for q in order if int(cand['gap'][q]) == int(cand['gap'][p]))
    return {
        'pos': p, 'day': store.days[i], 'rule_days': len(order), 'n_at_max_gap': n_at_max,
        'runner_up_day': scored_day(store, scored, nxt), 'conditions': {
            'a': bool(cand['cond_a'][p]), 'b': bool(cand['cond_b'][p]), 'c': bool(cand['cond_c'][p])},
        'pf': max(0, int(r['ceiling_J'][p])) / unit,
        'lag1_value': int(r['lag1_realised_J_idle'][p]) / unit,
        'mean28_value': int(r['mean28_realised_J_idle'][p]) / unit,
        'value_gap': int(cand['gap'][p]) / unit,
        'runner_up_value_gap': (int(cand['gap'][nxt]) / unit) if nxt is not None else None,
        'lag1_mae': int(err['lag1']['A'][p]) / (n_slots * dp.GRID),
        'mean28_mae': int(err['mean28']['A'][p]) / (n_slots * dp.GRID),
        'lag1_max_buy': (mb1 / dp.GRID) if mb1 is not None else None,
        'mean28_max_buy': (mb28 / dp.GRID) if mb28 is not None else None,
        'lag1_fc_at_max_buy': (int(F1[j1]) / dp.GRID) if j1 is not None else None,
        'lag1_max_buy_time': _slot_label(int(slots[j1])) if j1 is not None else None,
        'dip_licensed': dip, 'highlight_times': [_slot_label(int(s)) for s in slots[highlight]],
        'arrays': {'ex3_slots': slots.astype(float), 'ex3_prices': P / dp.GRID, 'ex3_lag1': F1 / dp.GRID,
                   'ex3_mean28': F28 / dp.GRID, 'ex3_band_lo': band_lo, 'ex3_band_hi': band_hi,
                   'ex3_schedule_ceiling': sched['ceiling'].astype(float),
                   'ex3_schedule_lag1': sched['lag1'].astype(float),
                   'ex3_schedule_mean28': sched['mean28'].astype(float),
                   'ex3_highlight': highlight.astype(float)}}


def scored_day(store: ZoneStore, scored: Sequence[int], p: Optional[int]) -> Optional[date]:
    return store.days[scored[p]] if p is not None else None


def ex3_axis(ex3: Mapping[str, Any]) -> Dict[str, Any]:
    """Price axis of the example day, from its arrays. Three spaces, in panel pixels: the annotation
    above the highest value, the legend rows below the lowest line, and a clearance under the range
    wash (the wash may pass between the legends). The scale is the largest that keeps all three;
    limits are whole EUR/MWh; ticks every EX3_TICK_STEP above the legend band.
    """
    a = ex3['arrays']
    lines_lo = float(min(a['ex3_prices'].min(), a['ex3_lag1'].min(), a['ex3_mean28'].min()))
    band_lo = float(a['ex3_band_lo'].min())
    hi_d = float(max(a['ex3_prices'].max(), a['ex3_lag1'].max(), a['ex3_mean28'].max(), a['ex3_band_hi'].max()))
    px_per_eur = min((EX3_PANEL_PX - EX3_ROOM_TOP_PX - EX3_ROOM_LEGEND_PX) / (hi_d - lines_lo),
                     (EX3_PANEL_PX - EX3_ROOM_TOP_PX - EX3_ROOM_BAND_PX) / (hi_d - band_lo))
    hi = hi_d + EX3_ROOM_TOP_PX / px_per_eur
    lim = [int(math.floor(hi - EX3_PANEL_PX / px_per_eur)), int(math.ceil(hi))]
    px_per_eur = EX3_PANEL_PX / (lim[1] - lim[0])                  # the scale the render will draw
    floor_value = lim[0] + EX3_ROOM_LEGEND_PX / px_per_eur
    first = int(math.ceil(floor_value / EX3_TICK_STEP)) * EX3_TICK_STEP
    ticks = list(range(first, lim[1] + 1, EX3_TICK_STEP))
    block = xp.axis_block(ticks, 'f0')
    block['lim'] = lim
    return block


def slot_biases(store: ZoneStore, scored: Sequence[int], r: Mapping[str, Any], curves) -> Dict[str, Any]:
    """Per cycled day, mean of (forecast - actual) over the plan's charge (discharge) quarter-hours,
    exact per day, then the mean over cycled days. Days without a cycle carry 0 in the daily arrays.
    """
    out: Dict[str, Any] = {}
    for f in ('lag1', 'mean28'):
        cycled = np.asarray(r[f'{f}_cycled'], dtype=bool)
        daily = {'buy': np.zeros(len(scored)), 'sell': np.zeros(len(scored))}
        for p, i in enumerate(scored):
            if not cycled[p]:
                continue
            s = r['schedules'][(p, f)]
            d = curves[f][p] - store.prices[i]
            for side, code in (('buy', 1), ('sell', -1)):
                mask = s == code
                daily[side][p] = int(d[mask].sum()) / (int(mask.sum()) * dp.GRID)
        m = int(cycled.sum())
        out[f] = {f'{side}_daily': daily[side] for side in daily}
        out[f].update({side: (math.fsum(daily[side][cycled]) / m) if m else None for side in daily})
    return out


def revenue_statistics(r: Mapping[str, Any], s: Mapping[str, Any]) -> Dict[str, Any]:
    """Aggregates from exact integer sums: revenue gap of the error winner to the value winner under
    both tie rules, and paid per planned (a plan that doesn't cycle adds zero to both sums).
    """
    ew, vw = s['error_winner'], s['value_winner']
    V_tot, V_act = s['V_tot'], s['V_act']
    out: Dict[str, Any] = {
        'revenue_gap_ew_vw': (1 - V_tot[ew] / V_tot[vw]) if (ew and vw and V_tot[vw]) else None,
        'revenue_gap_ew_vw_action': (1 - V_act[ew] / V_act[vw]) if (ew and vw and V_act[vw]) else None}
    for f in FORECASTS:
        cycled = np.asarray(r[f'{f}_cycled'], dtype=bool)
        planned = sum(int(v) for v in np.asarray(r[f'{f}_planned_J'])[cycled])
        out[f'{f}_planned_sum'] = planned
        out[f'{f}_paid_per_planned'] = (V_tot[f] / planned) if planned else None
        out[f'{f}_paid_per_planned_action'] = (V_act[f] / planned) if planned else None
    return out


def gate_g3(ex3: Optional[Mapping[str, Any]], arrays: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, Any]:
    """G-3: the example-day rule returns exactly one day (the tie break makes it unique) and its three
    conditions hold there; with the saved arrays the rule is re-derived from the daily arrays alone
    (independent of the exact integers that picked it) and must return the same day and count.
    """
    if ex3 is None:
        return {'id': 'G-3', 'name': 'ex3_rule', 'observed': 0, 'target': 1, 'tol': 'exact', 'passed': False,
                'note': 'no scored day qualifies under the example-day rule'}
    cond = ex3['conditions']
    out = {'id': 'G-3', 'name': 'ex3_rule', 'observed': 1, 'target': 1, 'tol': 'exact',
           'day': ex3['day'].isoformat(), 'qualifying_days': ex3['rule_days'], 'days_at_max_gap': ex3['n_at_max_gap'],
           'conditions': cond, 'passed': all(cond.values())}
    if arrays is not None:
        a = arrays
        qual = np.flatnonzero((2 * a['lag1_daily_mae'] <= a['mean28_daily_mae'])
                              & (a['mean28_daily_value'] > a['lag1_daily_value'])
                              & (a['mean28_daily_value_action'] > a['lag1_daily_value_action'])
                              & (a['lag1_daily_tied'] == 0))
        gap = a['mean28_daily_value'] - a['lag1_daily_value']
        best = min(qual.tolist(), key=lambda i: (-float(gap[i]), i)) if qual.size else None
        day = int(a['day_yyyymmdd'][best]) if best is not None else None
        want = int(ex3['day'].strftime('%Y%m%d'))
        out['from_arrays'] = {'day': day, 'qualifying_days': int(qual.size)}
        out['passed'] = out['passed'] and day == want and int(qual.size) == ex3['rule_days']
    return out


def gate_g4(pack: Mapping[str, Any]) -> Dict[str, Any]:
    """G-4: revenue_gap_ew_vw equals 1 - displayed share_ew / displayed share_vw to the displayed digit."""
    c = next(c for c in pack['reconciliation']['display_coherence'] if c['key'] == 'revenue_gap_ew_vw')
    return {'id': 'G-4', 'name': 'revenue_gap_coherence', 'observed': c['recomputed_from_displayed'],
            'target': c['displayed'], 'tol': 'the displayed digit', 'from': c['from'], 'passed': c['passed']}


def gate_g1(pack: Mapping[str, Any], baseline: Mapping[str, Any], arrays: Mapping[str, np.ndarray],
            baseline_dir: Path) -> Dict[str, Any]:
    """G-1: every number (stored, raw, display code, class), every array (bit for bit) and every
    zone-table cell of a baseline pack reproduces exactly in this run.
    """
    diffs: List[str] = []
    missing = object()
    for key in baseline['numbers']:
        for block in ('numbers', 'numbers_raw', 'display', 'class'):
            old, new = baseline[block].get(key, missing), pack[block].get(key, missing)
            if old is not new and old != new:                  # absent from both counts as the same
                diffs.append(f'{block}.{key}: {"absent" if old is missing else repr(old)} -> '
                             f'{"absent" if new is missing else repr(new)}')
    for name, pin in baseline['arrays'].items():
        old = np.load(baseline_dir / pin['path'], allow_pickle=False)
        new = np.ascontiguousarray(arrays[name], dtype=np.float64) if name in arrays else None
        if new is None or new.shape != old.shape or new.tobytes() != old.tobytes():
            diffs.append(f'arrays.{name}')
    if _clean(pack['zone_table']) != baseline['zone_table']:
        diffs.append('zone_table')
    # params, calls and gate records too; the only params allowed to change are the renamed labels
    renamed = {'ew_phrase', 'vw_phrase', 'caption_pair_a_phrase', 'caption_pair_b_phrase'}
    for key, old in baseline['params'].items():
        if key not in renamed and pack['params'].get(key, missing) != old:
            diffs.append(f'params.{key}')
    if _clean(pack['calls']) != baseline['calls']:
        diffs.append('calls')
    # gate records that exist when G-1 runs: R-1 to R-6, plus G-3 and G-4 from a newer baseline (R-7 and G-2
    # are added at write time, and the baseline's own G-1 points to its own baseline, so neither is compared)
    compared = {'R-1', 'R-2', 'R-3', 'R-4', 'R-5', 'R-6', 'G-3', 'G-4'}
    old_gates = [g for g in baseline['reconciliation']['gates'] if g['id'] in compared]
    new_gates = [g for g in _clean(pack['reconciliation']['gates']) if g['id'] in {x['id'] for x in old_gates}]
    if new_gates != old_gates:
        diffs.append('reconciliation.gates (' + ', '.join(sorted({g['id'] for g in old_gates})) + ')')
    return {'id': 'G-1', 'name': 'baseline_reproduces', 'observed': len(diffs), 'target': 0, 'tol': 'exact',
            'baseline_pack_hash': baseline['pack_hash'], 'numbers_checked': len(baseline['numbers']),
            'arrays_checked': len(baseline['arrays']), 'differences': diffs[:20], 'passed': not diffs}


def gate_g2(numbers: Mapping[str, Any], numbers_raw: Mapping[str, Any], arrays: Mapping[str, np.ndarray],
            params: Mapping[str, Any]) -> Dict[str, Any]:
    """G-2: the aggregates recomputed from the saved arrays alone, at R-7's tolerance (a number with no
    raw entry is exact as stored).
    """
    worst, checked = 0.0, 0
    ew, vw = params['error_winner'], params['value_winner']

    def compare(key, value):
        nonlocal worst, checked
        raw = numbers_raw[key] if key in numbers_raw else numbers.get(key)
        if raw is None or value is None:
            if (raw is None) != (value is None):
                worst = math.inf
            return
        worst = max(worst, abs(float(raw) - float(value)))
        checked += 1

    for rule, sx in (('', ''), ('_action', '_action')):
        compare(f'revenue_gap_ew_vw{sx}', 1 - arrays[f'{ew}_daily_value{rule}'].sum() / arrays[f'{vw}_daily_value{rule}'].sum())
    for f in FORECASTS:
        planned = (arrays[f'{f}_daily_planned'] * arrays[f'{f}_daily_cycled']).sum()
        compare(f'{f}_paid_per_planned', arrays[f'{f}_daily_value'].sum() / planned)
        compare(f'{f}_paid_per_planned_action', arrays[f'{f}_daily_value_action'].sum() / planned)
    for f in ('lag1', 'mean28'):
        cycled = arrays[f'{f}_daily_cycled'] > 0
        for side in ('buy', 'sell'):
            compare(f'{f}_{side}_slot_bias', math.fsum(arrays[f'{f}_daily_{side}_bias'][cycled]) / cycled.sum())
    compare('n_zone_durations', arrays['zone_share'].shape[0] * arrays['zone_share'].shape[1])
    if 'ex3_prices' in arrays:
        P = arrays['ex3_prices']
        for f in ('lag1', 'mean28'):
            buys = arrays[f'ex3_schedule_{f}'] == 1
            compare(f'ex3_{f}_max_buy', P[buys].max() if buys.any() else None)
            compare(f'ex3_{f}_mae', np.abs(arrays[f'ex3_{f}'] - P).mean())
    return {'id': 'G-2', 'name': 'aggregates_from_arrays', 'observed': worst, 'target': 0.0, 'tol': 1e-12,
            'n_checked': checked, 'passed': worst <= 1e-12}


def gate_g5(numbers: Mapping[str, Any], numbers_raw: Mapping[str, Any], params: Mapping[str, Any],
            arrays: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """G-5: ex3_lag1_fc_at_max_buy and its quarter-hour recomputed from the saved example-day arrays
    alone (ex3_lag1, ex3_prices, ex3_schedule_lag1, with ex3_slots for the clock): persistence's
    buys, the dearest one (first maximum, so the earliest on a tie), and persistence's forecast
    there. Forecast and price must match the pack's raw values at R-7's tolerance.
    """
    out: Dict[str, Any] = {'id': 'G-5', 'name': 'ex3_forecast_at_dearest_buy', 'target': 0.0, 'tol': 1e-12}
    if 'ex3_prices' not in arrays:
        return dict(out, observed=None, passed=False, note='no ex3 day, so no dearest buy')
    P, F = arrays['ex3_prices'], arrays['ex3_lag1']
    buys = np.flatnonzero(arrays['ex3_schedule_lag1'] == 1)
    if not buys.size:
        return dict(out, observed=None, passed=False, note='persistence bought nothing on the ex3 day')
    j = int(buys[np.argmax(P[buys])])
    fc, dearest, when = float(F[j]), float(P[j]), _slot_label(int(arrays['ex3_slots'][j]))

    def raw(key):
        return numbers_raw[key] if key in numbers_raw else numbers.get(key)

    pinned = (raw('ex3_lag1_fc_at_max_buy'), raw('ex3_lag1_max_buy'))
    worst = (max(abs(fc - float(pinned[0])), abs(dearest - float(pinned[1])))
             if None not in pinned else math.inf)
    out.update(observed=worst, from_arrays={'time': when, 'max_buy': dearest, 'fc': fc},
               time_param=params.get('ex3_lag1_max_buy_time'),
               passed=worst <= 1e-12 and when == params.get('ex3_lag1_max_buy_time'))
    return out


# ------------------------------------------------------------------ reconciliation gates
def _days_of(frame: pd.DataFrame, zone: str, order: str) -> Dict[int, List[np.ndarray]]:
    """A zone's days as integer price arrays in period order, grouped by day length."""
    z = frame[frame['zone'] == zone].sort_values(['date_local', order], kind='mergesort')
    days = z['date_local'].to_numpy()
    cuts = np.flatnonzero(days[1:] != days[:-1]) + 1
    groups: Dict[int, List[np.ndarray]] = {}
    for arr in np.split(dp.to_grid(z['value'].to_numpy()), cuts):
        groups.setdefault(arr.size, []).append(arr)
    return groups


def gate_r1(hourly: pd.DataFrame, spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """R-1: this optimiser at hourly step, k = 8, on the hourly file over the earlier study's window:
    1 - sum of the floored ceiling / sum of the unordered proxy, against that study's values.
    """
    lo, hi = spec['window']
    k = spec['k']
    frame = hourly[(hourly['date_local'] >= pd.Timestamp(lo)) & (hourly['date_local'] <= pd.Timestamp(hi))]
    out = []
    for zone, target in spec['targets'].items():
        ceil, proxy, n_days = 0, 0, 0
        for T, arrays in _days_of(frame, zone, 'ora').items():
            P = np.stack(arrays)
            ceil += sum(int(j) for j in _floored(dp.solve_batch_int(P, k, ETA_NUM, ETA_DEN)['J']))
            proxy += sum(dp.unordered_proxy_int(p, k, ETA_NUM, ETA_DEN) for p in arrays)
            n_days += len(arrays)
        observed = 100.0 * (1.0 - ceil / proxy)
        out.append({'id': 'R-1', 'name': 'hourly_feasibility_gap', 'zone': zone, 'observed': observed,
                    'target': target, 'tol': spec['tol_pp'], 'abs_diff': abs(observed - target), 'n_days': n_days,
                    'window': [lo, hi], 'sum_ceiling_eur_mwh_k': str(ceil / (ETA_NUM * dp.GRID)),
                    'sum_proxy_eur_mwh_k': str(proxy / (ETA_NUM * dp.GRID)),
                    'passed': bool(abs(observed - target) <= spec['tol_pp'])})
    return out


def gate_r2(qh: pd.DataFrame, hourly: pd.DataFrame, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """R-2: southern-union quarter-hour zeros against 4 x the hourly union zeros, exact."""
    lo, hi = pd.Timestamp(spec['window'][0]), pd.Timestamp(spec['window'][1])
    q = qh[(qh['date_local'] >= lo) & (qh['date_local'] <= hi) & qh['zone'].isin(spec['zones'])]
    h = hourly[(hourly['date_local'] >= lo) & (hourly['date_local'] <= hi) & hourly['zone'].isin(spec['zones'])]
    q_zero = int((q.groupby(['date_local', 'periodo'])['value'].min() == 0.0).sum())
    h_zero = int((h.groupby(['date_local', 'ora'])['value'].min() == 0.0).sum())
    observed = [q_zero, 4 * h_zero]
    target = [spec['qh_zeros'], spec['hourly_zeros_x4']]
    return {'id': 'R-2', 'name': 'southern_union_zeros', 'observed': observed, 'target': target, 'tol': 'exact',
            'window': list(spec['window']), 'passed': observed == target}


def gate_r3(store: ZoneStore, scored: Sequence[int], res: Mapping[int, Any], curves, durations: Sequence[int],
            *, seed: int, milp_days: int) -> Dict[str, Any]:
    """R-3: the exact optimiser against the integer programme on raw values: seeded scored days x the
    durations x {realised, lag1, mean28}, both clock-change days, and every day whose raw ceiling is <= 0."""
    n = len(scored)
    rng = np.random.default_rng(seed)
    picked = sorted(rng.choice(n, size=min(milp_days, n), replace=False).tolist())
    cases: List[Tuple[str, int, str, int]] = []
    for p in picked:
        for k in durations:
            for c in ('realised', 'lag1', 'mean28'):
                cases.append(('seeded', scored[p], c, k))
    skipped = []
    for iso in ('2026-03-29', '2025-10-26'):
        i = next((j for j, d in enumerate(store.days) if d.isoformat() == iso), None)
        if i is None:
            continue
        for k in durations:
            for c in ('realised', 'lag1', 'mean28'):
                if c == 'mean28' and i < MEAN_WINDOW:
                    skipped.append(f'{iso} {c} k={k}: no 28-day window')
                    continue
                cases.append(('clock change', i, c, k))
    for k in durations:
        for p in np.flatnonzero(res[k]['ceiling_J'] <= 0):
            cases.append(('raw ceiling <= 0', scored[int(p)], 'realised', k))
    worst, n_cases = 0.0, 0
    for _label, i, c, k in cases:
        P = store.prices[i] if c == 'realised' else forecast_periods(store, i, c)[0]
        exact = dp.value_from_J(dp.solve_batch_int(P, k, ETA_NUM, ETA_DEN)['J'][0], k, ETA_NUM)
        reference = dp.milp_one_cycle(P / dp.GRID, k, ETA)
        worst = max(worst, abs(exact - reference))
        n_cases += 1
    return {'id': 'R-3', 'name': 'dp_vs_integer_programme', 'observed': worst, 'target': 0.0, 'tol': 1e-6,
            'n_cases': n_cases, 'seeded_days': [store.days[scored[p]].isoformat() for p in picked],
            'skipped': skipped, 'passed': bool(worst <= 1e-6)}


def gate_r6(store: ZoneStore, scored: Sequence[int], durations: Sequence[int], *, seed: int,
            probe_days: int) -> Dict[str, Any]:
    """R-6: corrupt every price of day t and after; the three forecasts and their plans for day t must
    be bit-identical, and a planted forecaster that reads day t's own prices must be caught."""
    n = len(scored)
    rng = np.random.default_rng(seed + 1)
    probes = {0, n - 1}
    after_spring = next((p for p, i in enumerate(scored) if store.days[i].isoformat() == '2026-03-30'), None)
    if after_spring is not None:
        probes.add(after_spring)
    probes |= set(rng.choice(n, size=min(probe_days, n), replace=False).tolist())
    changed, caught = 0, True
    for p in sorted(probes):
        i = scored[p]
        bad = store.corrupted_from(i)
        for f in FORECASTS + ('oracle',):
            F0, F1 = forecast_periods(store, i, f)[0], forecast_periods(bad, i, f)[0]
            same = np.array_equal(F0, F1)
            for k in durations:
                a, b = dp.solve_batch_int(F0, k, ETA_NUM, ETA_DEN), dp.solve_batch_int(F1, k, ETA_NUM, ETA_DEN)
                same &= (np.array_equal(a['J'], b['J']) and np.array_equal(a['schedule_idle'], b['schedule_idle'])
                         and np.array_equal(a['schedule_action'], b['schedule_action']))
            if f == 'oracle':
                caught &= not same
            elif not same:
                changed += 1
    return {'id': 'R-6', 'name': 'causality_probe', 'observed': changed, 'target': 0, 'tol': 'exact',
            'probe_days': [store.days[scored[p]].isoformat() for p in sorted(probes)],
            'corruption': 'every price of day t and after reversed in time and lifted by 0.07',
            'control_caught': bool(caught), 'passed': bool(changed == 0 and caught)}


def gate_r7(numbers_raw: Mapping[str, Any], zone_table: Mapping[str, Any], arrays: Mapping[str, np.ndarray],
            durations: Sequence[int], zones: Sequence[str]) -> Dict[str, Any]:
    """R-7: every share in the pack reproduces from the saved daily arrays, read back through an
    in-memory save and load, before anything is written (1e-12)."""
    loaded = {}
    for name, values in arrays.items():
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(values, dtype=np.float64), allow_pickle=False)
        buf.seek(0)
        loaded[name] = np.load(buf, allow_pickle=False)
    worst, checked = 0.0, 0

    def compare(key, value):
        nonlocal worst, checked
        if key in numbers_raw and numbers_raw[key] is not None:
            worst = max(worst, abs(float(numbers_raw[key]) - float(value)))
            checked += 1

    for k in durations:
        sx = SUFFIX[k]
        pf = loaded[f'pf_daily{sx}']
        for f in FORECASTS:
            compare(f'{f}_share{sx}', loaded[f'{f}_daily_value{sx}'].sum() / pf.sum())
            compare(f'{f}_share_action{sx}', loaded[f'{f}_daily_value_action{sx}'].sum() / pf.sum())
    month = loaded['month_index_by_day'].astype(np.int64)
    for f in FORECASTS:
        by_month = loaded[f'{f}_share_by_month']
        for m in range(by_month.size):
            sel = month == m
            den = loaded['pf_daily'][sel].sum()
            if den > 0:
                worst = max(worst, abs(by_month[m] - loaded[f'{f}_daily_value'][sel].sum() / den))
                checked += 1
    shares = loaded['zone_share']
    for zi, z in enumerate(zones):
        for ki, k in enumerate(durations):
            for fi, f in enumerate(FORECASTS):
                for ri, rule in enumerate(('', '_action')):
                    ref = zone_table[z][f'{HOURS[k]}h'][f'{f}_share{rule}']
                    if ref is not None:
                        worst = max(worst, abs(shares[zi, ki, fi, ri] - ref))
                        checked += 1
    return {'id': 'R-7', 'name': 'shares_from_arrays', 'observed': worst, 'target': 0.0, 'tol': 1e-12,
            'n_checked': checked, 'passed': bool(worst <= 1e-12)}


# ------------------------------------------------------------------ pack
class _Numbers:
    """Adds numbers to a pack and keeps the book of withheld ones for their abstain cautions."""

    def __init__(self, pack):
        self.pack = pack
        self.withheld: List[str] = []

    def add(self, key: str, value: Any, cls: str, display: str) -> None:
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if hasattr(value, 'item') and getattr(value, 'shape', None) == ():
            value = value.item()
        xp.add_number(self.pack, key, value, cls=cls, display=display)
        if value is None:
            self.withheld.append(key)


def _abstain_stat(key: str) -> str:
    for stat in sorted(ABSTAIN_LABELS, key=len, reverse=True):
        if key == stat or key.startswith(stat + '_'):
            return stat
    raise ReconciliationError(f'A01: {key} is withheld and no abstain label covers it.')


def build_pack(inputs: Mapping[str, Any], computed: Mapping[str, Any], *, seed: int,
               script_path: Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    canon = _canon()
    manifest, store = inputs['manifest'], inputs['store']
    s = computed['stats']
    res = computed['results_hero']
    err = computed['errors_hero']
    durations = computed['durations']
    pack = xp.new_pack(POST_ID)
    nb = _Numbers(pack)
    n_days = computed['n_days']

    # counts, the bracket, errors
    nb.add('n_days', n_days, 'descriptive', 'int')
    nb.add('eta', ETA, 'descriptive', 'pct0')
    nb.add('pf_total', s['pf_total'], 'descriptive', 'f0')
    nb.add('pf_per_day', s['pf_per_day'], 'descriptive', 'f0')
    nb.add('pf_zero_days', s['pf_zero_days'], 'descriptive', 'int')
    for f in FORECASTS:
        nb.add(f'{f}_share', s[f'{f}_share'], 'descriptive', 'pct0')
        nb.add(f'{f}_share_action', s[f'{f}_share_action'], 'descriptive', 'pct1')
        for key in ('loss_days', 'skipped_days', 'tied_days', 'cd_ties'):
            nb.add(f'{f}_{key}', s[f'{f}_{key}'], 'descriptive', 'int')
        nb.add(f'{f}_mae', s[f'{f}_mae'], 'descriptive', 'f1')
        nb.add(f'{f}_rmse', s[f'{f}_rmse'], 'descriptive', 'f1')
    nb.add('mean28_mae_vs_lag1_pct', s['mean28_mae_vs_lag1_pct'], 'descriptive', 'pct0')
    nb.add('err_pct', s['err_pct'], 'descriptive', 'pct0')
    nb.add('tie_band_lo', s['tie_band_lo'], 'descriptive', 'pct1')
    nb.add('tie_band_hi', s['tie_band_hi'], 'descriptive', 'pct1')
    nb.add('feas_gap_2h', s['feas_gap_2h'], 'descriptive', 'pct1')
    nb.add('reversal_count', computed['reversal_count'], 'descriptive', 'int')

    # revenue aggregates, slot biases and the example day, all descriptive
    rv = s['revenue']
    nb.add('revenue_gap_ew_vw', rv['revenue_gap_ew_vw'], 'descriptive', 'pct0')
    nb.add('revenue_gap_ew_vw_action', rv['revenue_gap_ew_vw_action'], 'descriptive', 'pct0')
    for f in FORECASTS:
        nb.add(f'{f}_paid_per_planned', rv[f'{f}_paid_per_planned'], 'descriptive', 'pct0')
        nb.add(f'{f}_paid_per_planned_action', rv[f'{f}_paid_per_planned_action'], 'descriptive', 'pct0')
    nb.add('n_zone_durations', sum(len(row) for row in computed['zone_table'].values()), 'descriptive', 'int')
    for f in ('lag1', 'mean28'):
        for side in ('buy', 'sell'):
            nb.add(f'{f}_{side}_slot_bias', s['slot_bias'][f][side], 'descriptive', 'f1')
    ex3 = s['ex3']
    if ex3 is not None:
        nb.add('ex3_rule_days', ex3['rule_days'], 'descriptive', 'int')
        for key, display in (('pf', 'f0'), ('lag1_value', 'f0'), ('mean28_value', 'f0'), ('value_gap', 'f0'),
                             ('runner_up_value_gap', 'f0'), ('lag1_mae', 'f1'), ('mean28_mae', 'f1'),
                             ('lag1_max_buy', 'f0'), ('mean28_max_buy', 'f0'),
                             ('lag1_fc_at_max_buy', 'f0')):
            if ex3[key] is not None:                       # a missing runner-up or buy is absent, never withheld
                nb.add(f'ex3_{key}', ex3[key], 'descriptive', display)

    # the three means and their intervals (the mean is descriptive, the interval is the test)
    for key, (lo, hi, _bl), display in (('gap', s['gap_ci'], 'f0'),
                                        ('diff_mean28_minus_lag1', s['value_diff_ci'], 'f0'),
                                        ('diff_mae_lag1_minus_mean28', s['mae_diff_ci'], 'f1')):
        mean = s['gap_mean'] if key == 'gap' else s[key]
        nb.add('gap_mean' if key == 'gap' else key, mean, 'descriptive', display)
        nb.add(f'{key}_ci_lo', lo, 'test', display)
        nb.add(f'{key}_ci_hi', hi, 'test', display)
    nb.add('share_se', s['share_se'], 'test', 'pct1')
    for name in MOMENT_SERIES:
        m = s['moments'][name]
        nb.add(f'{name}_moment_nu', m['nu'], 'descriptive', 'f2')
        nb.add(f'{name}_moment_nu_ci_lo', m['lo'], 'test', 'f2')
        nb.add(f'{name}_moment_nu_ci_hi', m['hi'], 'test', 'f2')
        nb.add(f'{name}_moment_delicensed', int(m['delicensed']), 'test', 'int')

    # day by day, the pair (lag1, mean28) and, when the winners form another pair, that pair
    p = s['pair']
    for key, value in (('pair_lag1_more_accurate_days', p['a_more_accurate_days']),
                       ('pair_lag1_earns_more_days', p['a_earns_more_days']), ('pair_tie_days', p['tie_days']),
                       ('pair_error_tie_days', p['error_tie_days']), ('pair_differ_days', p['differ_days']),
                       ('pair_agreement_days', p['agreement_days'])):
        nb.add(key, value, 'descriptive', 'int')
    for key in ('agreement_share', 'agreement_share_all_days', 'agreement_share_rmse'):
        nb.add(f'pair_{key}', p[key], 'descriptive', 'pct0')
    for name, (lo, hi) in (('boot', p['boot']), ('wilson', p['wilson'])):
        nb.add(f'pair_agreement_{name}_lo', lo, 'test', 'pct0')
        nb.add(f'pair_agreement_{name}_hi', hi, 'test', 'pct0')
    for key, value in zip(('quadrant_lag1_accurate_earns_more', 'quadrant_lag1_accurate_earns_less',
                           'quadrant_mean28_accurate_earns_more', 'quadrant_mean28_accurate_earns_less'),
                          p['quadrants']):
        nb.add(key, value, 'descriptive', 'int')
    p2 = s['pair2']
    if p2 is not None:
        for key in ('a_more_accurate_days', 'a_earns_more_days', 'tie_days', 'error_tie_days', 'differ_days',
                    'agreement_days'):
            nb.add(f'pair2_{key}', p2[key], 'descriptive', 'int')
        for key in ('agreement_share', 'agreement_share_all_days', 'agreement_share_rmse'):
            nb.add(f'pair2_{key}', p2[key], 'descriptive', 'pct0')
        for name, (lo, hi) in (('boot', p2['boot']), ('wilson', p2['wilson'])):
            nb.add(f'pair2_agreement_{name}_lo', lo, 'test', 'pct0')
            nb.add(f'pair2_agreement_{name}_hi', hi, 'test', 'pct0')
        for key, value in zip(('a_accurate_earns_more', 'a_accurate_earns_less', 'b_accurate_earns_more',
                               'b_accurate_earns_less'), p2['quadrants']):
            nb.add(f'pair2_quadrant_{key}', value, 'descriptive', 'int')
    tw = s['three_way']
    nb.add('three_way_unique_days', tw['unique_days'], 'descriptive', 'int')
    nb.add('three_way_agreement_days', tw['agreement_days'], 'descriptive', 'int')
    nb.add('three_way_agreement_share', tw['share'], 'descriptive', 'pct0')
    nb.add('n_months', s['n_months'], 'descriptive', 'int')
    nb.add('mean28_beats_lag1_months', s['mean28_beats_lag1_months'], 'descriptive', 'int')
    nb.add('n_days_before_monthly_table', s['n_days_before_monthly_table'], 'descriptive', 'int')

    # the 4-hour and 8-hour rows
    for k, row in s['durations'].items():
        sx = SUFFIX[k]
        nb.add(f'pf_per_day{sx}', row['pf_per_day'], 'descriptive', 'f0')
        nb.add(f'pf_zero_days{sx}', row['pf_zero_days'], 'descriptive', 'int')
        for f in FORECASTS:
            nb.add(f'{f}_share{sx}', row[f'{f}_share'], 'descriptive', 'pct0')
            nb.add(f'{f}_share_action{sx}', row[f'{f}_share_action'], 'descriptive', 'pct1')
            nb.add(f'{f}_loss_days{sx}', row[f'{f}_loss_days'], 'descriptive', 'int')
            nb.add(f'{f}_skipped_days{sx}', row[f'{f}_skipped_days'], 'descriptive', 'int')
        nb.add(f'pair_agreement_share{sx}', row['pair_agreement_share'], 'descriptive', 'pct0')

    # pack only: fill-rule sensitivity, float run, the first exploratory window
    sens = s['sensitivity']
    nb.add('n_days_sens', sens['n_days'], 'descriptive', 'int')
    for f in FORECASTS:
        nb.add(f'{f}_share_sens', sens['shares'][f], 'descriptive', 'pct1')
    nb.add('float_run_plans', s['float_run_plans'], 'descriptive', 'int')
    nb.add('float_run_diff_plans', sum(v for row in s['float_run'].values() for v in row.values()),
           'descriptive', 'int')
    for f in FORECASTS:
        nb.add(f'{f}_float_run_diff_plans', sum(s['float_run'][k][f] for k in durations), 'descriptive', 'int')
    if s['s13'] is not None:
        for key, value in s['s13'].items():
            if key == 'last_day':
                continue
            display = ('int' if isinstance(value, int) else 'f1' if key.endswith('_mae') else
                       'f0' if key == 'pf_per_day' else 'pct1' if key.startswith('tie_band') or '_action' in key
                       else 'pct0')
            nb.add(f'{key}_s13', value, 'descriptive', display)

    # withheld numbers: one caution per statistic, or the run stops
    abstained: Dict[str, str] = {}
    for key in nb.withheld:
        stat = _abstain_stat(key)
        abstained.setdefault(stat, ABSTAIN_LABELS[stat])

    # params: every value an int or a string (the schema refuses a float there)
    ew, vw, vwo = s['error_winner'], s['value_winner'], s['value_winner_action']
    branch = s['branch']
    if branch == 'R':
        caption_pair = 'pair' if {ew, vw} == {'lag1', 'mean28'} else 'pair2'
        pa, pb = ew, vw
    else:
        caption_pair, pa, pb = 'pair', 'lag1', 'mean28'
    first, last = computed['scored_days'][0], computed['scored_days'][-1]
    boot = p['boot'] if caption_pair == 'pair' else p2['boot']
    covers_half = (boot[0] is not None and boot[1] is not None and boot[0] <= 0.5 <= boot[1])
    pack['params'] = {
        'k': HERO_K, 'k_4h': 16, 'k_8h': 32, 'hours_hero': HOURS[8], 'hours_4h': HOURS[16], 'hours_8h': HOURS[32],
        'mean_window_days': MEAN_WINDOW, 'burn_in_days': BURN_IN, 'eta': f'{ETA_NUM}/{ETA_DEN}',
        'eta_num': ETA_NUM, 'eta_den': ETA_DEN, 'eta_pct': 85, 'ci_level_pct': 95, 'reps': computed['reps'],
        'zone_hero': HERO_ZONE, 'first_day_used': first.isoformat(), 'first_scored_day': first.isoformat(),
        'last_scored_day': last.isoformat(), 'first_scored_day_label': _day_label(first),
        'last_scored_day_label': _day_label(last), 'n_days_loaded': computed['n_loaded'],
        'expected_last_delivery_day': inputs['expected_last_day'], 'tie_rule': 'idle', 'tie_rule_other': 'action',
        'charge_discharge_tie_priority': 'charge',
        'tie_band_rule': 'caution when the band as printed (pct1) is 2.0 points or wider',
        'fill_rule': ('a slot the source day lacks comes from the latest earlier day under the same rule; '
                      'mean28 averages the window days that have the slot'),
        'lag1_filled_slots': computed['fill']['lag1']['slots'], 'lag1_filled_days': computed['fill']['lag1']['days'],
        'lag7_filled_slots': computed['fill']['lag7']['slots'], 'lag7_filled_days': computed['fill']['lag7']['days'],
        'mean28_short_window_slots': computed['fill']['mean28']['slots'],
        'mean28_short_window_days': computed['fill']['mean28']['days'],
        'price_grid': '1e-6 EUR/MWh', 'carry_grid': '1e-10 EUR/MWh', 'arithmetic': 'exact, int64 per day, int across days',
        'rank_by_error': s['rank_by_error'], 'rank_by_value': s['rank_by_value'],
        'rank_by_value_action': s['rank_by_value_action'], 'error_winner': ew, 'value_winner': vw,
        'value_winner_action': vwo, 'outcome_branch': branch, 'ew_phrase': PHRASES[ew], 'vw_phrase': PHRASES[vw],
        'caption_pair': caption_pair, 'caption_pair_a': pa, 'caption_pair_b': pb,
        'caption_pair_a_phrase': PHRASES[pa], 'caption_pair_b_phrase': PHRASES[pb],
        'pair_a': 'lag1', 'pair_b': 'mean28', 'pair_agreement_ci_covers_half': 'yes' if covers_half else 'no',
        'month_labels': ','.join(s['month_labels']), 'monthly_table_from': s['monthly_table_from'],
        'month_index_rule': 'month_index_by_day indexes the month arrays; a day before the table carries -1',
        'sensitivity_dropped_days': ','.join(sens['dropped']), 's13_last_day': SCRATCH_END,
        'zone_order': ','.join(computed['zones']), 'duration_order': ','.join(str(k) for k in durations),
        'forecast_order': ','.join(FORECASTS),
        'ex1_day': s['examples']['ex1']['day'], 'ex2_day': s['examples']['ex2']['day'],
        'ex_rule': ('ex1: the lag1 daily share nearest the median of the daily shares; ex2: the largest value '
                    'difference, mean28 minus lag1; ties take the earliest'),
        'p2_gates': 'run' if computed['p2_gates'] else 'skipped (fixture)'}
    if p2 is not None:
        pack['params'].update({'pair2_a': p2['a'], 'pair2_b': p2['b']})
    pack['params']['ex3_rule'] = EX3_RULE
    if ex3 is None:
        pack['params']['ex3_day'] = 'none'
    else:
        pack['params'].update({
            'ex3_day': ex3['day'].isoformat(), 'ex3_day_label': _weekday_label(ex3['day']),
            'ex3_dip_licensed': 'yes' if ex3['dip_licensed'] else 'no',
            'ex3_runner_up_day': ex3['runner_up_day'].isoformat() if ex3['runner_up_day'] else 'none',
            'ex3_highlight_times': ','.join(ex3['highlight_times']) or 'none',
            'ex3_lag1_max_buy_time': ex3['lag1_max_buy_time'] or 'none',
            'ex3_band_rule':(f'the {EX3_BAND[0]}th and {EX3_BAND[1]}th percentiles per wall-clock slot over the '
                              f'mean28 window days that have the slot, numpy linear interpolation')})
    for name in MOMENT_SERIES:
        m = s['moments'][name]
        pack['params'][f'moment_verdict_{name}'] = m['verdict']
        pack['params'][f'moment_mean_exists_{name}'] = str(m['mean_exists'])
        pack['params'][f'moment_variance_exists_{name}'] = str(m['variance_exists'])

    # display coherence: a public number a reader can recompute from the displayed ones
    coherence = display_coherence(pack)
    pack['params']['display_coherence_err_pct'] = 'pass' if coherence[0]['passed'] else 'fail'
    g4 = next(c for c in coherence if c['key'] == 'revenue_gap_ew_vw')
    pack['params']['display_coherence_revenue_gap'] = 'pass' if g4['passed'] else 'fail'

    # cautions, in a fixed order, each with the numbers it covers
    covers: Dict[str, List[str]] = {}
    if manifest['last_day'] < inputs['expected_last_day']:
        xp.add_caution(pack, 'stale_data', f'Data end {manifest["last_day"]}: the latest published delivery day '
                                           f'was not available at compute time.')
    band = pack['numbers']['tie_band_lo'], pack['numbers']['tie_band_hi']
    if None not in band and round(1000 * band[1]) - round(1000 * band[0]) >= 10 * TIE_BAND_POINTS:
        xp.add_caution(pack, 'tie_band', f"Tie rule: persistence's share moves {xp.display_text(band[0], 'pct1')} to "
                                         f"{xp.display_text(band[1], 'pct1')} across the two tie rules.")
        covers['tie_band'] = ['lag1_share', 'tie_band_lo', 'tie_band_hi']
    gaps = pack['numbers']['revenue_gap_ew_vw'], pack['numbers']['revenue_gap_ew_vw_action']
    if None not in gaps and abs(round(100 * gaps[0]) - round(100 * gaps[1])) >= TIE_BAND_POINTS:
        xp.add_caution(pack, 'revenue_gap_tie_band', f'Tie rule: the gap is {xp.display_text(gaps[0], "pct0")} or '
                                                     f'{xp.display_text(gaps[1], "pct0")} across the two tie rules.')
        covers['revenue_gap_tie_band'] = ['revenue_gap_ew_vw', 'revenue_gap_ew_vw_action']
    if branch == 'N':
        xp.add_caution(pack, 'ranking_not_licensed', CAUTIONS['ranking_not_licensed'])
        covers['ranking_not_licensed'] = [f'{f}_share' for f in FORECASTS]
    if any(s['moments'][name]['delicensed'] for name in MOMENT_SERIES):
        xp.add_caution(pack, 'moment_delicensed', CAUTIONS['moment_delicensed'])
        covers['moment_delicensed'] = ['gap_ci_lo', 'gap_ci_hi', 'diff_mean28_minus_lag1_ci_lo',
                                       'diff_mean28_minus_lag1_ci_hi', 'diff_mae_lag1_minus_mean28_ci_lo',
                                       'diff_mae_lag1_minus_mean28_ci_hi', 'share_se']
    for stat, label in abstained.items():
        xp.add_caution(pack, f'abstain_{stat}', f'{label}: the primitive returned no value, so the number is withheld.')
    if inputs['fonts'].fallback:
        xp.add_caution(pack, 'mock', f'Mock render: numbers are from a stale window ending {manifest["last_day"]}.')
    for key, keys in covers.items():
        pack['params'][f'covers_{key}'] = ','.join(keys)
    for c in pack['cautions']:
        voice_lint.assert_voice(c['text'], names=FORBIDDEN_NAMES, where=f'caution {c["key"]}')

    months = sorted(store['months'])
    q_manifest = inputs['manifest']
    pack['data'] = {
        'dataset_id': 'gme_mgp_quarterhour', 'adapter': 'gme_mgp_qh',
        'source_files': [{'path': paths.lane_relative(inputs['qh_path']), 'sha256': q_manifest['sha256'],
                          'role': 'quarter-hour prices'},
                         {'path': paths.lane_relative(inputs['hourly_path']),
                          'sha256': inputs['hourly_manifest']['sha256'],
                          'role': 'hourly companion: calendar source, gates R-1 and R-2'}],
        'window': list(q_manifest['window']), 'last_delivery_day': q_manifest['last_day'],
        'derived_utc': q_manifest['derived_utc'],
        'raw_store': {'path': 'applications/data_raw/gme', 'months': months,
                      'partial': [m for m in months if store['months'][m] != 'complete'],
                      'n_files': int(store['n_zip_files']), 'fetch_ran': bool(q_manifest['fetch_ran']),
                      'qh_days': int(store['qh_days'])},
        'granularity': 'PT15', 'units': gme_mgp.UNITS, 'series': [HERO_ZONE],
        'rows_used': int(sum(computed['slots_per_day'])), 'structural_notes': [
            'prices floored at zero by market rule',
            'quarter-hour prices from 2025-10-01, the market time unit change',
            'on the 25-hour day local hour 2 occurs twice and on the 23-hour day it does not occur; forecasts '
            'align on local wall-clock hour and quarter',
            'the first 28 delivery days are the burn-in of the 28-day average and are not scored'],
        'validation': dict(inputs['validation']), 'validation_hourly': dict(inputs['validation_hourly']),
        'brief': {'path': paths.lane_relative(inputs['brief_path']), 'sha256': inputs['brief_sha']}}
    lane_files = ('common/dispatch.py', 'common/adapters/gme_mgp.py', 'common/exhibit_pack.py',
                  'common/calendar_it_mgp.py', 'common/derive_clean_gme.py', 'common/voice_lint.py', 'common/paths.py')
    import scipy
    import arch
    pack['code'] = {'exhibit_script_sha256': canon.sha256_file(script_path),
                    'framework_modules': paths.framework_pins(FRAMEWORK),
                    'acquisition_modules': paths.acquisition_pins(),
                    'lane_modules': {f: canon.sha256_file(LANE_ROOT / f) for f in lane_files},
                    'libraries': {'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__,
                                  'arch': arch.__version__, 'python': sys.version.split()[0]},
                    'fonts': inputs['fonts'].pack_record(), 'theme': {'ground': 'dark', 'thread': 'energy'},
                    'seed': int(seed)}
    pack['calls'] = [_clean(c) for c in computed['calls']]
    pack['zone_table'] = _clean(computed['zone_table'])
    pack['axes'] = {'months': {'ticks': list(range(len(s['month_labels']))),
                               'labels': [f'{MONTHS[int(m[5:7]) - 1]} {m[:4]}' for m in s['month_labels']]}}
    if ex3 is not None:                                    # example-day axes, stored for the render
        pack['axes']['ex3_price'] = ex3_axis(ex3)
        pack['axes']['ex3_hours'] = {'ticks': [0, 6, 12, 18, 24], 'labels': ['00:00', '06:00', '12:00', '18:00', '24:00']}
    pack['reconciliation'] = {
        'gates': [_clean(g) for g in computed['gates']],
        'notes': ['R-1 and R-2 compare with the figures of the earlier study, typed as constants; '
                  'no file of that note is read.',
                  'Q01 printed a raw hourly spread index, a different object; it is not compared.',
                  'The float-run count counts the plans a float64 run of the same recursion schedules '
                  'differently; the first exploratory run was float.'],
        'display_coherence': coherence,
        'exact_sums': {'A_tot': {f: str(v) for f, v in s['A_tot'].items()},
                       'V_tot': {f: str(v) for f, v in s['V_tot'].items()},
                       'V_act': {f: str(v) for f, v in s['V_act'].items()},
                       'ceiling_sum': str(sum(int(c) for c in _floored(res[HERO_K]['ceiling_J'])))},
        'sensitivity': {'dropped_days': sens['dropped'], 'n_days': sens['n_days']},
        'float_run': {str(k): v for k, v in s['float_run'].items()}}

    arrays = build_arrays(computed, s, res, err)
    return pack, arrays


def display_coherence(pack: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Recompute a public number from the displayed numbers it rests on; record every check."""
    num, disp, prm = pack['numbers'], pack['display'], pack['params']
    out = []
    ew, vw = prm['error_winner'], prm['value_winner']
    for key, a, b in (('err_pct', f'{vw}_mae', f'{ew}_mae'), ('mean28_mae_vs_lag1_pct', 'mean28_mae', 'lag1_mae')):
        shown_a, shown_b, shown = num[a], num[b], num[key]
        recomputed = (xp.round_for_display(shown_a / shown_b - 1, disp[key]) if shown_b else None)
        out.append({'key': key, 'from': [a, b], 'displayed': xp.display_text(shown, disp[key]),
                    'recomputed_from_displayed': xp.display_text(recomputed, disp[key]),
                    'passed': recomputed == shown})
    # G-4: the revenue gap equals 1 - displayed share_ew / displayed share_vw to the displayed digit
    key, a, b = 'revenue_gap_ew_vw', f'{ew}_share', f'{vw}_share'
    shown_a, shown_b, shown = num[a], num[b], num[key]
    recomputed = xp.round_for_display(1 - shown_a / shown_b, disp[key]) if shown_b else None
    out.append({'key': key, 'from': [a, b], 'displayed': xp.display_text(shown, disp[key]),
                'recomputed_from_displayed': xp.display_text(recomputed, disp[key]),
                'passed': shown is not None and recomputed == shown})
    return out


def build_arrays(computed, s, res, err) -> Dict[str, np.ndarray]:
    days = computed['scored_days']
    r8 = res[HERO_K]
    arrays: Dict[str, np.ndarray] = {
        'day_yyyymmdd': np.array([d.year * 10000 + d.month * 100 + d.day for d in days], dtype=float),
        'slots_per_day': computed['slots_per_day'].astype(float),
        'month_index_by_day': s['month_index'].astype(float)}
    for k in computed['durations']:
        sx = SUFFIX[k]
        rk = res[k]
        pf = _floored(rk['ceiling_J']) / UNIT[k]
        arrays[f'pf_daily{sx}'] = pf
        arrays[f'pf_daily_raw{sx}'] = rk['ceiling_J'] / UNIT[k]
        for f in FORECASTS:
            arrays[f'{f}_daily_value{sx}'] = rk[f'{f}_realised_J_idle'] / UNIT[k]
            arrays[f'{f}_daily_value_action{sx}'] = rk[f'{f}_realised_J_action'] / UNIT[k]
    arrays['pf_cum'] = np.cumsum(arrays['pf_daily'])
    ceil8 = _floored(r8['ceiling_J'])
    positive = np.flatnonzero(ceil8 > 0)
    arrays['share_day_index'] = positive.astype(float)
    for f in FORECASTS:
        arrays[f'{f}_daily_planned'] = r8[f'{f}_planned_J'] / UNIT[HERO_K]
        arrays[f'{f}_daily_cycled'] = r8[f'{f}_cycled'].astype(float)
        arrays[f'{f}_daily_tied'] = r8[f'{f}_tied'].astype(float)
        arrays[f'{f}_cum_value'] = np.cumsum(arrays[f'{f}_daily_value'])
        arrays[f'{f}_daily_mae'] = err[f]['daily_mae']
        arrays[f'{f}_daily_rmse'] = err[f]['daily_rmse']
        arrays[f'{f}_daily_share'] = r8[f'{f}_realised_J_idle'][positive] / ceil8[positive]
    for name in ('gap', 'value_diff', 'mae_diff', 'share_z'):
        arrays[f'{name}_daily'] = np.asarray(s['series'][name], dtype=float)
    for key in ('pair', 'pair2'):
        p = s[key]
        if p is None:
            continue
        a, b = ('lag1', 'mean28') if key == 'pair' else (p['a'], p['b'])
        arrays[f'{key}_d_mae'] = err[a]['daily_mae'] - err[b]['daily_mae']
        arrays[f'{key}_d_value'] = (r8[f'{a}_realised_J_idle'] - r8[f'{b}_realised_J_idle']) / UNIT[HERO_K]
        arrays[f'{key}_quadrant'] = p['quad'].astype(float)
        arrays[f'{key}_agree_flag'] = p['agree'].astype(float)
        arrays[f'{key}_differ_flag'] = p['differ'].astype(float)
    months = s['month_labels']
    arrays['n_days_by_month'] = np.array([s['by_month'][m]['n_days'] for m in months], dtype=float)
    arrays['pf_by_month'] = np.array([s['by_month'][m]['pf_per_day'] for m in months], dtype=float)
    for f in FORECASTS:
        arrays[f'{f}_share_by_month'] = np.array([np.nan if s['by_month'][m][f] is None else s['by_month'][m][f]
                                                  for m in months], dtype=float)
    zt = computed['zone_table']
    zones, durations = computed['zones'], computed['durations']
    code = {f: i for i, f in enumerate(FORECASTS)}
    arrays['zone_share'] = np.array([[[[zt[z][f'{HOURS[k]}h'][f'{f}_share{r}'] for r in ('', '_action')]
                                       for f in FORECASTS] for k in durations] for z in zones], dtype=float)
    arrays['zone_mae'] = np.array([[zt[z]['2h'][f'{f}_mae'] for f in FORECASTS] for z in zones], dtype=float)
    arrays['zone_winners'] = np.array([[[code[zt[z][f'{HOURS[k]}h'][w]] for w in ('error_winner', 'value_winner',
                                                                                 'value_winner_action')]
                                        for k in durations] for z in zones], dtype=float)
    arrays['zone_branch'] = np.array([[{'R': 0, 'A': 1, 'N': 2}[zt[z][f'{HOURS[k]}h']['branch']] for k in durations]
                                      for z in zones], dtype=float)
    arrays['zone_pair_agreement'] = np.array([[np.nan if zt[z][f'{HOURS[k]}h']['pair_agreement_share'] is None
                                               else zt[z][f'{HOURS[k]}h']['pair_agreement_share'] for k in durations]
                                              for z in zones], dtype=float)
    for tag, ex in s['examples'].items():
        arrays[f'{tag}_slots'] = ex['slots'].astype(float)
        arrays[f'{tag}_prices'] = np.asarray(ex['prices'], dtype=float)
        for f in FORECASTS:
            arrays[f'{tag}_{f}'] = np.asarray(ex['curves'][f], dtype=float)
        for name, sched in ex['schedules'].items():
            arrays[f'{tag}_schedule_{name}'] = sched.astype(float)
    # daily slot biases behind the four means (0 on a day without a cycle) and the example day
    for f in ('lag1', 'mean28'):
        for side in ('buy', 'sell'):
            arrays[f'{f}_daily_{side}_bias'] = np.asarray(s['slot_bias'][f][f'{side}_daily'], dtype=float)
    if s['ex3'] is not None:
        arrays.update({k: np.asarray(v, dtype=float) for k, v in s['ex3']['arrays'].items()})
    return arrays


def write_outputs(pack: Dict[str, Any], arrays: Mapping[str, np.ndarray], out_path,
                  computed: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """R-7 first, in memory; then the arrays, their pins, the pack, and a read-back as a render would."""
    canon = _canon()
    gate = gate_r7(pack['numbers_raw'], computed['zone_table'], arrays, computed['durations'], computed['zones'])
    if not gate['passed']:
        raise ReconciliationError(f'R-7: a share does not reproduce from the arrays (max diff {gate["observed"]!r})')
    pack['reconciliation']['gates'].append(_clean(gate))
    g2 = gate_g2(pack['numbers'], pack['numbers_raw'], arrays, pack['params'])
    if not g2['passed']:
        raise ReconciliationError(f'G-2: an aggregate does not reproduce from the arrays '
                                  f'(max diff {g2["observed"]!r})')
    pack['reconciliation']['gates'].append(_clean(g2))
    target = paths.require_in_lane(out_path)
    array_dir = target.parent / 'arrays'
    # every array serialised and pinned in memory, and the pack validated, before a byte reaches the disk
    blobs: Dict[str, bytes] = {}
    pins: Dict[str, Any] = {}
    for name, values in arrays.items():
        data = np.ascontiguousarray(values, dtype=np.float64)
        buffer = io.BytesIO()
        np.save(buffer, data, allow_pickle=False)
        blobs[name] = buffer.getvalue()
        pins[name] = {'path': f'arrays/{name}.npy', 'sha256': hashlib.sha256(blobs[name]).hexdigest(),
                      'shape': list(data.shape), 'dtype': 'float64'}
    pack['arrays'] = pins
    xp.assert_valid(pack, cautions_declared=CAUTIONS)
    array_dir.mkdir(parents=True, exist_ok=True)
    for name, blob in blobs.items():
        path = array_dir / f'{name}.npy'
        path.write_bytes(blob)
        if canon.sha256_file(path) != pins[name]['sha256']:
            raise ReconciliationError(f'R-7: {path.name} does not hash on disk to its in-memory pin')
    stray = sorted(p.name for p in array_dir.glob('*.npy') if p.stem not in pins)
    if stray:
        print(f'note: arrays/ holds files this pack does not pin (earlier runs; never read): {stray}')
    digest = xp.write_pack(target, pack, cautions_declared=CAUTIONS, overwrite=True)
    shipped = xp.load_pack(target, verify_files=True, cautions_declared=CAUTIONS)
    return digest, shipped


# ------------------------------------------------------------------ caption
def _caption_templates(pack: Mapping[str, Any]) -> List[Tuple[str, str, Dict[str, str], Dict[str, Optional[str]]]]:
    """(where, template, slot map, literals) for caption lines 1 to 7."""
    prm = pack['params']
    ew, vw, branch = prm['error_winner'], prm['value_winner'], prm['outcome_branch']
    hero = {'2': 'params.hours_hero'}
    if branch == 'R':
        tail = (' with an error <err_pct> higher.' if prm['display_coherence_err_pct'] == 'pass'
                else ' with a mean absolute error of <mae_vw> €/MWh against <mae_ew>.')
        line2 = ('On a 2-hour battery at one cycle a day, <ew_phrase>, the most accurate of the three, captures '
                 '<share_ew> of what a perfect forecast would earn; <vw_phrase> captures <share_vw>' + tail)
    elif branch == 'A':
        line2 = ('On a 2-hour battery at one cycle a day, the most accurate of the three forecasts, <ew_phrase>, '
                 'also earns the most: <share_ew> of what a perfect forecast would earn.')
    else:
        line2 = ("On a 2-hour battery at one cycle a day, persistence captures <lag1_share> of what a perfect "
                 "forecast would earn.")
    map2 = {'ew_phrase': 'params.ew_phrase', 'vw_phrase': 'params.vw_phrase', 'share_ew': f'{ew}_share',
            'share_vw': f'{vw}_share', 'err_pct': 'err_pct', 'mae_vw': f'{vw}_mae', 'mae_ew': f'{ew}_mae'}
    cp = prm['caption_pair']
    map3 = {'pair_a_phrase': 'params.caption_pair_a_phrase', 'pair_b_phrase': 'params.caption_pair_b_phrase',
            'pair_agreement_share': f'{cp}_agreement_share', 'agree_ci_lo': f'{cp}_agreement_boot_lo',
            'agree_ci_hi': f'{cp}_agreement_boot_hi'}
    return [
        ('caption.1', "Italian day-ahead prices, Sud zone, quarter-hours: a forecast that feeds a storage dispatch is "
                      "graded on its error, and the schedule is paid on the day's prices.", {}, {}),
        ('caption.2', line2, map2, hero),
        ('caption.3', 'Day by day, between <pair_a_phrase> and <pair_b_phrase>, the one with the lower error earns more '
                      'on <pair_agreement_share> of the days on which their values differ (<agree_ci_lo> to '
                      '<agree_ci_hi> on a 95% dependence-aware interval).', map3, {'95': 'params.ci_level_pct'}),
        ('caption.4', "What a forecast can add over persistence: <gap_mean> €/MWh of capacity a day on average, "
                      "<gap_ci_lo> to <gap_ci_hi> on a 95% dependence-aware interval; persistence's plan cycled at a "
                      "loss on <lag1_loss_days> days.", {}, {'95': 'params.ci_level_pct'}),
        ('caption.5', "The 4-hour battery: persistence <lag1_share_4h>, the 28-day average <mean28_share_4h>; "
                      "the 8-hour: <lag1_share_8h> and <mean28_share_8h>.", {},
         {'4': 'params.hours_4h', '28': 'params.mean_window_days', '8': 'params.hours_8h'}),
        ('caption.6', 'The same scale applies to any forecast that feeds a constrained decision.', {}, {}),
        ('caption.7', 'I deployed an exact state-of-charge dynamic programme checked against an integer programme, '
                      'decision-based forecast evaluation, a stationary bootstrap interval and a moment admissibility '
                      'check before it.', {}, {})]


def _candidate_templates(pack: Mapping[str, Any]) -> List[Tuple[str, str, Dict[str, str], Dict[str, Optional[str]]]]:
    """The two optional caption lines, the 28 tied to the window like every other line."""
    w28 = {'28': 'params.mean_window_days'}
    return [
        ('candidate.1', 'Ranked by revenue, persistence earns <revenue_gap_ew_vw> less than a 28-day average whose '
                        'error is <err_pct> higher.', {}, w28),
        ('candidate.2', "Persistence's plan was paid <lag1_paid_per_planned> of what it expected; a 28-day "
                        "average's, <mean28_paid_per_planned>.", {}, w28)]


def _caption_bank(pack: Mapping[str, Any], st: xp.Stamper) -> List[str]:
    """Lines that moved off the image and stay for the caption. Data lines are stamped (every digit a
    pack key or a fixed literal); the method details read the pack's call and gate records.
    """
    w28 = {'28': 'params.mean_window_days'}
    rows = [
        ('bank.paid', 'Paid per expected: persistence <lag1_paid_per_planned> (other tie rule '
                      '<lag1_paid_per_planned_action>), weekly persistence <lag7_paid_per_planned>, 28-day average '
                      '<mean28_paid_per_planned> (other tie rule <mean28_paid_per_planned_action>).', w28),
        ('bank.coin', 'Day by day, the lower error earns more on <pair_agreement_share> of the days on which values '
                      'and errors differ, <pair_agreement_boot_lo> to <pair_agreement_boot_hi> on a 95% '
                      'dependence-aware interval.', {'95': 'params.ci_level_pct'}),
        ('bank.shares', 'Captured share of a perfect forecast: 28-day average <mean28_share> against persistence '
                        '<lag1_share>.', w28),
        ('bank.zones', 'The reversal holds in <reversal_count> of <n_zone_durations> zone and battery pairs.', {}),
        ('bank.months', 'The 28-day average earns more than persistence in <mean28_beats_lag1_months> of '
                        '<n_months> months.', w28),
        ('bank.mae', "The year's MAE, €/MWh: persistence <lag1_mae>, weekly persistence <lag7_mae>, 28-day average "
                     '<mean28_mae>.', w28),
        ('bank.bias', 'Slot bias, forecast minus actual, €/MWh: persistence buys <lag1_buy_slot_bias> and sells '
                      '<lag1_sell_slot_bias>; the 28-day average buys <mean28_buy_slot_bias> and sells '
                      '<mean28_sell_slot_bias>.', w28),
        ('bank.ties', "Both tie rules: persistence's share <tie_band_lo> to <tie_band_hi>; the revenue gap "
                      '<revenue_gap_ew_vw> or <revenue_gap_ew_vw_action>.', {}),
        ('bank.float', 'Float run: <float_run_diff_plans> of <float_run_plans> plans schedule differently in floats.',
         {}),
        ('bank.wilson', 'Wilson cross-check of the agreement share: <pair_agreement_wilson_lo> to '
                        '<pair_agreement_wilson_hi>.', {})]
    out = ['## Caption bank (moved off the image, kept for the caption)', '',
           'Data lines, never caption sentences as they stand.', '']
    for where, template, literals in rows:
        text = st.fill(template, {}, where=where, literals=literals)
        voice_lint.assert_voice(text, names=FORBIDDEN_NAMES, where=where)
        out.append(f'- {text}')
    blocks = [(c['series'], c['params'].get('block_size')) for c in pack['calls'] if 'block_size' in c.get('params', {})]
    out += ['', 'Method details, read from the pack records (not stamped: record values, never caption text):', '',
            '- block lengths of the stationary bootstrap: ' + '; '.join(f'{s} {b}' for s, b in blocks),
            f'- hashing: pack `{pack.get("pack_hash", "(in memory)")}`, brief `{pack["data"]["brief"]["sha256"]}`, '
            f'source files ' + ', '.join(f'`{f["sha256"][:12]}`' for f in pack['data']['source_files']),
            f'- the moment gate: {sum(1 for c in pack["calls"] if c["fn"] == "moment_validity")} moment_validity calls, '
            'before any interval', '']
    return out


def caution_covers(pack: Mapping[str, Any]) -> Dict[str, List[str]]:
    """number key -> the caution keys that cover it (abstain by prefix, the others by their params)."""
    out: Dict[str, List[str]] = {}
    for c in pack['cautions']:
        key = c['key']
        if key.startswith('abstain_'):
            keys = [k for k, v in pack['numbers'].items() if v is None and xp.abstain_prefix_covers(key, k)]
        else:
            keys = [k for k in pack['params'].get(f'covers_{key}', '').split(',') if k]
        for k in keys:
            out.setdefault(k, []).append(key)
    return out


def write_caption(pack: Mapping[str, Any], path) -> Path:
    """caption.md: the numbers block, the caption lines filled from the pack, the outcome and the
    claims table. Written from the pack as shipped (it quotes the hash), LF only. Every line is
    stamped (every digit a pack key or a fixed literal) and passes both screens.
    """
    prm, numbers, display, klass = pack['params'], pack['numbers'], pack['display'], pack['class']
    covers = caution_covers(pack)
    global_cautions = [c for c in pack['cautions'] if c['key'] in ('stale_data', 'mock')]
    st = xp.Stamper(pack)
    filled = []
    for where, template, slot_map, literals in _caption_templates(pack):
        text = st.fill(template, slot_map, where=where, literals=literals)
        voice_lint.assert_voice(text, names=FORBIDDEN_NAMES, where=where)
        filled.append((where, text))
    lines = [f'# {pack["post_id"]} · caption numbers', '',
             'Generated by the exhibit from the pack. Every number below is `numbers.<key>` rendered through the '
             'display conventions; nothing here is typed by hand. The final caption is written '
             'from this file.', '',
             f'Pack hash: `{pack["pack_hash"]}`', '',
             f'Scored days: {prm["first_scored_day_label"]} to {prm["last_scored_day_label"]} · outcome branch: '
             f'{prm["outcome_branch"]} · error winner {prm["error_winner"]} · value winner {prm["value_winner"]} '
             f'(other tie rule: {prm["value_winner_action"]})', '', '## Cautions', '']
    if pack['cautions']:
        lines += [f'- `{c["key"]}` ({"on asset" if CAUTION_ON_ASSET.get(c["key"], False) else "pack and caption"}): '
                  f'{c["text"]}' for c in pack['cautions']]
    else:
        lines += ['(none)']
    lines += ['', '## Numbers', '']
    if global_cautions:
        lines += [f'All numbers: `{c["key"]}`.' for c in global_cautions] + ['']
    lines += ['| pack key | displayed | class | caution |', '|---|---|---|---|']
    lines += [f'| `{k}` | {xp.display_text(numbers[k], display[k])} | {klass[k]} | {", ".join(covers.get(k, [])) or "-"} |'
              for k in sorted(numbers)]
    lines += ['', '## Caption lines', '',
              'Written in full and over length on purpose: the final caption is cut to 110 words.', '']
    by_line: Dict[str, List[str]] = {}
    for stamp in st.rows:
        for _fragment, key in stamp.parts:
            if key.startswith('numbers.'):
                by_line.setdefault(stamp.where, []).append(key[len('numbers.'):])
    for where, text in filled:
        lines += [f'### Line {where.split(".")[1]}', '', text, '']
        attached = sorted({c for k in by_line.get(where, []) for c in covers.get(k, [])})
        for c in pack['cautions']:
            if c['key'] in attached:
                lines += [f'Caution for this line: {c["text"]}', '']
    cp = prm['caption_pair']
    lines += [st.fill('Data line under line 3 (never a caption sentence): the textbook interval on the same share is '
                      '<w_lo> to <w_hi>; 0.5 inside the dependence-aware interval: <covers_half>.',
                      {'w_lo': f'{cp}_agreement_wilson_lo', 'w_hi': f'{cp}_agreement_wilson_hi',
                       'covers_half': 'params.pair_agreement_ci_covers_half'},
                      where='caption.3.data', literals={'3': None, '0.5': None}), '']
    # two optional caption lines, stamped and screened like the ones above. They name persistence as the most
    # accurate forecast and the 28-day mean as the top earner, so they're written only when the pack says so
    # (branch R with those winners and a coherent err_pct)
    lines += ['## Candidate lines', '']
    if (prm['outcome_branch'] == 'R' and prm['error_winner'] == 'lag1' and prm['value_winner'] == 'mean28'
            and prm['display_coherence_err_pct'] == 'pass'):
        for where, template, slot_map, literals in _candidate_templates(pack):
            text = st.fill(template, slot_map, where=where, literals=literals)
            voice_lint.assert_voice(text, names=FORBIDDEN_NAMES, where=where)
            lines += [f'- {text}']
    else:
        lines += ['(not written: this pack does not have persistence as the error winner and the 28-day average as '
                  'the value winner in branch R, with a coherent err_pct)']
    lines += [''] + _caption_bank(pack, st)
    lines += ['## Outcome', '',
              f'- ranking by error (pooled MAE): {prm["rank_by_error"]}',
              f'- ranking by value, default tie rule: {prm["rank_by_value"]}',
              f'- ranking by value, other tie rule: {prm["rank_by_value_action"]}',
              f'- branch {prm["outcome_branch"]}: ' + {
                  'R': 'the value winner is the same under both tie rules and differs from the error winner.',
                  'A': 'the value winner is the same under both tie rules and is the error winner.',
                  'N': 'the value winner changes with the tie rule.'}[prm['outcome_branch']],
              f'- caption line 3 uses the pair ({prm["caption_pair_a"]}, {prm["caption_pair_b"]}), '
              f'keys `{prm["caption_pair"]}_*`.', '']
    lines += ['## Display coherence', '', '| key | from | displayed | recomputed from displayed | passed |',
              '|---|---|---|---|---|']
    lines += [f'| `{c["key"]}` | {", ".join(c["from"])} | {c["displayed"]} | {c["recomputed_from_displayed"]} | '
              f'{c["passed"]} |' for c in pack['reconciliation']['display_coherence']]
    words = [(where, len(text.split())) for where, text in filled]
    lines += ['', '## Word count', '', '| line | words |', '|---|---|']
    lines += [f'| {where} | {n} |' for where, n in words]
    lines += [f'| total | {sum(n for _, n in words)} (budget 110) |', '']
    lines += ['## Claims table', '', '| line | sentence as filled | pack keys | classes | caution |', '|---|---|---|---|---|']
    for stamp in st.rows:
        keys = [key for _frag, key in stamp.parts if not key.startswith('literal')]
        nums = [k[len('numbers.'):] for k in keys if k.startswith('numbers.')]
        classes = sorted({klass[k] for k in nums}) or ['no number']
        cautions = sorted({c for k in nums for c in covers.get(k, [])})
        lits = [key for _frag, key in stamp.parts if key.startswith('literal')]
        lines.append(f'| {stamp.where} | {stamp.text} | {", ".join(keys + lits) or "no pack key"} | '
                     f'{", ".join(classes)} | {", ".join(cautions) or "-"} |')
    lines += ['', '## Slot map', '', '| line | fragment | pack key |', '|---|---|---|']
    for stamp in st.rows:
        lines += [f'| {stamp.where} | {frag} | {key} |' for frag, key in stamp.parts]
    return xp.write_text_lf(path, '\n'.join(lines) + '\n')


# --------------------------------------------------------------------- main
def _print_report(pack: Mapping[str, Any], computed: Mapping[str, Any], digest: str) -> None:
    numbers, display, klass = pack['numbers'], pack['display'], pack['class']
    print('\n--- numbers (as they will appear)')
    for key in sorted(numbers):
        print(f'  {key:<44} {xp.display_text(numbers[key], display[key]):>12}   [{klass[key]}]')
    print('\n--- params')
    for key in sorted(pack['params']):
        print(f'  {key:<40} {pack["params"][key]}')
    print('\n--- reconciliation gates')
    for g in pack['reconciliation']['gates']:
        extra = f' zone {g["zone"]}' if 'zone' in g else ''
        print(f'  {g["id"]:<4} {g["name"]:<28}{extra:<10} observed {g["observed"]!r:<32} target {g["target"]!r:<16} '
              f'tol {g["tol"]!r:<8} passed {g["passed"]}')
    print('\n--- zone table (pack only)')
    print(f'  {"zone":<5} {"dur":<4} {"branch":<6} {"error":<7} {"value":<7} {"value*":<7} '
          + ' '.join(f'{f + " share":>12}' for f in FORECASTS) + f' {"pair agree":>11}')
    for z, row in pack['zone_table'].items():
        for dur, cell in row.items():
            shares = ' '.join(f'{xp.display_text(cell[f + "_share"], "pct1"):>12}' for f in FORECASTS)
            print(f'  {z:<5} {dur:<4} {cell["branch"]:<6} {cell["error_winner"]:<7} {cell["value_winner"]:<7} '
                  f'{cell["value_winner_action"]:<7} {shares} {xp.display_text(cell["pair_agreement_share"], "pct1"):>11}')
    print('\n--- cautions')
    for c in pack['cautions'] or []:
        print(f'  {c["key"]}: {c["text"]}')
    if not pack['cautions']:
        print('  (none)')
    print(f'\npack hash: {digest}')


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Compute the Q02 exhibit pack.')
    parser.add_argument('--clean', required=True, help='the quarter-hour clean file')
    parser.add_argument('--hourly', required=True, help='the hourly clean file of the same last day')
    parser.add_argument('--expected-last-day', required=True, help='the chosen window end')
    parser.add_argument('--brief-sha', required=True, help='sha256 of brief.md, pinned by this run')
    parser.add_argument('--out', default=str(Path(__file__).resolve().parent / 'exhibit_pack.json'))
    parser.add_argument('--report', default=None, help='override the quarter-hour validation report path')
    parser.add_argument('--hourly-report', default=None, help='override the hourly validation report path')
    parser.add_argument('--raw-dir', default=None, help='override the shared raw store (tests)')
    parser.add_argument('--allow-fallback-fonts', action='store_true', help='smoke only: adds the mock caution')
    parser.add_argument('--baseline-pack', default=None,
                        help='a copy of the previous pack: gate G-1 requires every number and array to reproduce')
    args = parser.parse_args(argv)

    try:
        inputs = load_inputs(args.clean, args.hourly, args.expected_last_day, brief_sha=args.brief_sha,
                             allow_fallback=args.allow_fallback_fonts, report=args.report,
                             hourly_report=args.hourly_report, store_dir=args.raw_dir)
    except ValidationGateError as exc:
        print(f'REFUSED (validation gate): {exc}')
        return EXIT_VALIDATION
    except ExhibitError as exc:
        if str(exc).startswith('I06'):
            print(f'REFUSED (fonts): {exc}')
            return EXIT_FONTS
        print(f'REFUSED (input): {exc}')
        return EXIT_VALIDATION
    except gme_mgp.AdapterError as exc:
        print(f'REFUSED (adapter): {exc}')
        return EXIT_VALIDATION

    manifest = inputs['manifest']
    seed = int(manifest['last_day'].replace('-', ''))
    print(f'clean file : {paths.lane_relative(inputs["qh_path"])} @ {manifest["sha256"][:12]}')
    print(f'hourly     : {paths.lane_relative(inputs["hourly_path"])} @ {inputs["hourly_manifest"]["sha256"][:12]}')
    print(f'window     : {manifest["window"][0]} .. {manifest["window"][1]} ({manifest["rows"]} rows, '
          f'{manifest["n_days"]} days, last delivery day {manifest["last_day"]})')
    print(f'validation : {inputs["validation"]["overall"]} · {inputs["validation"]["report"]}')
    print(f'brief      : {paths.lane_relative(inputs["brief_path"])} @ {inputs["brief_sha"][:12]}')
    print(f'seed       : {seed}')
    started = time.perf_counter()
    try:
        computed = compute(inputs['qh'], hourly=inputs['hourly'], seed=seed)
    except ReconciliationError as exc:
        print(f'REFUSED (reconciliation): {exc}')
        return EXIT_RECONCILIATION
    except ExhibitError as exc:
        print(f'REFUSED (input): {exc}')
        return EXIT_VALIDATION
    elapsed = time.perf_counter() - started
    try:
        pack, arrays = build_pack(inputs, computed, seed=seed, script_path=Path(__file__).resolve())
        # the later gates join here, so a pack built for a fixture (no example day) stays valid
        pack['reconciliation']['gates'] += [_clean(gate_g3(computed['stats']['ex3'], arrays)), _clean(gate_g4(pack)),
                                            _clean(gate_g5(pack['numbers'], pack['numbers_raw'], pack['params'],
                                                           arrays))]
        required = set(REQUIRED_GATES) | set(SESSION_B_GATES) | set(SESSION_C_GATES)
        if args.baseline_pack is not None:
            base_path = paths.require_in_lane(args.baseline_pack)
            baseline = xp.load_pack(base_path, verify_files=True, cautions_declared=None)
            pack['reconciliation']['gates'].append(_clean(gate_g1(pack, baseline, arrays, base_path.parent)))
            required.add('G-1')
        ids = {g['id'] for g in pack['reconciliation']['gates']} | {'R-7', 'G-2'}
        if ids != required:
            raise ReconciliationError(f'R: the gate list {sorted(ids)} is not {sorted(required)}')
        failed = [g for g in pack['reconciliation']['gates'] if not g['passed']]
        if failed:
            raise ReconciliationError('G: a later gate failed, so no pack is written:\n  ' + '\n  '.join(
                f'{g["id"]} {g["name"]}: observed {g["observed"]!r}, target {g["target"]!r}'
                + (f'; differences {g["differences"]}' if g.get('differences') else '') for g in failed))
        digest, shipped = write_outputs(pack, arrays, args.out, computed)
    except ReconciliationError as exc:
        print(f'REFUSED (reconciliation): {exc}')
        return EXIT_RECONCILIATION
    except xp.PackError as exc:                      # validated before any write, so nothing was written
        print(f'REFUSED (pack): {exc}')
        return EXIT_RECONCILIATION
    caption = write_caption(shipped, Path(args.out).resolve().parent / 'caption.md')
    _print_report(shipped, computed, digest)
    print(f'pack       : {paths.lane_relative(Path(args.out))}')
    print(f'caption    : {paths.lane_relative(caption)}')
    print(f'arrays     : {len(shipped["arrays"])} ({", ".join(sorted(shipped["arrays"]))})')
    print(f'compute    : {elapsed:.1f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
