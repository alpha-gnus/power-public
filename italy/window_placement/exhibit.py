"""Where the last seven delivery days sit among every other seven-day window.

Computes the output pack only; the render reads it and never recomputes.

Exact circular-rotation placement of the observed 7 days among all n - 1 other positions, with
the i.i.d. day shuffle next to it as the textbook contrast. Rotation never reorders days, so
wide-swing days stay clustered in the reference; the shuffle loses that clustering and calls the
week rarer than it is.

Two gates decide whether anything is written:
  1. the local enumeration reproduces the primitive's exact p, per zone and statistic;
  2. the local seeded shuffle reproduces the primitive's sampled p for the headline zone.
Either failing exits 4 and writes nothing (the histogram wouldn't match the p on the image).

Two more guard the input: the clean file must hash to its manifest pin, and its validation
report must be GREEN and about the same window and row count (exit 3).

Run:  python -B exhibit.py --clean <hourly csv> --expected-last-day YYYY-MM-DD
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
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

from common import derive_clean_gme as drv                  # noqa: E402
from common import exhibit_pack as xp                       # noqa: E402
from common import paths                                    # noqa: E402
from common import placement                                # noqa: E402
from common import qu4nt_theme as theme                     # noqa: E402
from common.adapters import gme_mgp                         # noqa: E402
from scipy.stats import gaussian_kde                        # noqa: E402

inference = paths.load_framework_module('s22_inference')

POST_ID = 'Q01_window_placement'
HERO_ZONE = 'SUD'
WINDOW_DAYS = 7
N_PERM = 99_999          # 4,999 left the textbook tail at 5 hits
BLOCK_LEN = 1
SINCE_YEAR = '2024'
STATS = ('swing', 'level_change', 'tb8')
# panel titles, also the <stat_label> of an abstain caution
BIN_W = 4.0                      # tails histogram bin, EUR/MWh
KDE_GRID = 801
KDE_RULE = 'scott'
NEEDLE_MAX_FRAC = 0.686          # the needle stays in the left 68.6%, so the stat block fits
BARS_DAYS = 84
MONTHS = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')     # never strftime: that follows the OS locale
WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')          # same reason
QUARTER_LABELS = ('January to March', 'April to June', 'July to September',
                  'October to December')
EN_DASH = '–'              # en dash for date ranges

STAT_LABELS = {'swing': 'Daily swing',
               'level_change': 'Day-to-day change of the daily mean price',
               'tb8': '8-hour spread index'}
STRUCTURAL_NOTES = [
    'prices floored at zero by market rule',
    'from 2025-10-01 an hourly price is the mean of four quarter-hours, which smooths a daily '
    'max or min slightly (swing and the 8-hour spread index alike, the day-to-day level change not at all)',
    'on zero days the three southern zones clear identically']
# the caution table: nothing else may reach a pack
CAUTIONS = {
    'stale_data': 'Data end <last_delivery_day>: the latest published delivery day was not available at compute time.',
    'abstain_*': '<stat_label>: the placement returned no value, so the number is withheld.',
    'mock': 'Mock render: numbers are from a stale window ending <last_delivery_day>.'}

_WINDOW_LINE = re.compile(r'^Window:\s*(\S+)\s*→\s*(\S+)\s*·\s*hourly files parsed:\s*(\d+)'
                          r'\s*·\s*rows:\s*(\d+)\s*$')
_OVERALL_LINE = re.compile(r'^Overall:\s*\*\*(\w+)\*\*\s*$')

EXIT_VALIDATION = 3
EXIT_RECONCILIATION = 4
EXIT_FONTS = 5


class ExhibitError(RuntimeError):
    """The input did not describe itself the way the manifest says it does."""


class ValidationGateError(ExhibitError):
    """The clean file's validation report is missing, not GREEN, or about another window."""


class ReconciliationError(RuntimeError):
    """A local enumeration did not reproduce the primitive."""


# ------------------------------------------------------------------- inputs
def read_validation(report_path: Path, manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """Validation gate: GREEN, and about this window and this row count.

    The report is read at the name the manifest implies (report_name(last_day)), not found by
    listing qa/, so a report left by another derivation can't green-light this one.
    """
    if not report_path.is_file():
        raise ValidationGateError(f'V10: no validation report at {paths.lane_relative(report_path)}; '
                                  f'derive the clean file before computing on it')
    text = report_path.read_text(encoding='utf-8')
    overall = None
    window_line = None
    for line in text.splitlines():
        hit = _OVERALL_LINE.match(line.strip())
        if hit:
            overall = hit.group(1)
        hit = _WINDOW_LINE.match(line.strip())
        if hit:
            window_line = hit
    if overall != 'GREEN':
        raise ValidationGateError(f'V11: the validation report says {overall!r}, not GREEN. '
                                  f'A pack is never computed on a RED derivation.')
    if window_line is None:
        raise ValidationGateError('V12: the validation report carries no Window line to check')
    first, last, _parsed, rows = window_line.groups()
    if [first, last] != list(manifest['window']):
        raise ValidationGateError(f'V13: the report covers {first}..{last} but the clean file declares '
                                  f'{manifest["window"][0]}..{manifest["window"][1]}')
    if int(rows) != int(manifest['rows']):
        raise ValidationGateError(f'V14: the report counts {rows} rows, the clean file holds '
                                  f'{manifest["rows"]}')
    canon = paths.load_framework_module('s3_canonical')
    return {'report': paths.lane_relative(report_path), 'sha256': canon.sha256_file(report_path),
            'overall': 'GREEN'}


def week_label(start, end) -> str:
    """`7-13 Sep` inside one month, `28 Sep - 4 Oct` across two, with an en dash.

    English months come from the fixed table above; strftime('%b') follows the OS locale and would
    put an Italian month on an English image.
    """
    if (start.year, start.month) == (end.year, end.month):
        return f'{start.day}{EN_DASH}{end.day} {MONTHS[end.month - 1]}'
    return (f'{start.day} {MONTHS[start.month - 1]} {EN_DASH} '
            f'{end.day} {MONTHS[end.month - 1]}')


def day_label(day) -> str:
    """`Sun 13 Sep`, English, from the fixed tables."""
    return f'{WEEKDAYS[day.weekday()]} {day.day} {MONTHS[day.month - 1]}'


def hour_label(ora: int) -> str:
    """The adapter's `ora` h is the local interval (h-1):00 to h:00, printed `15-16h`."""
    return f'{int(ora) - 1}{EN_DASH}{int(ora)}h'


def load_inputs(clean, expected_last_day, *, allow_fallback: bool = False,
                report: Optional[str] = None, store_dir=None) -> Dict[str, Any]:
    """Resolve and gate every input, in order, before a single statistic is computed."""
    canon = paths.load_framework_module('s3_canonical')
    clean_path = paths.require_in_lane(clean)
    manifest_path = clean_path.with_name(clean_path.name + drv.MANIFEST_SUFFIX)
    if not clean_path.is_file():
        raise ExhibitError(f'I01: no clean file at {paths.lane_relative(clean_path)}')
    if not manifest_path.is_file():
        raise ExhibitError(f'I02: the clean file has no sidecar manifest: {manifest_path.name}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    actual = canon.sha256_file(clean_path)
    if actual != manifest['sha256']:
        raise ExhibitError(f'I03: {clean_path.name} hashes to {actual[:12]} but its manifest pins '
                           f'{manifest["sha256"][:12]}')
    if clean_path.name != drv.out_name(manifest['last_day']):
        raise ExhibitError(f'I04: {clean_path.name} breaks the name rule for last day '
                           f'{manifest["last_day"]}')
    if not isinstance(manifest.get('fetch_ran'), bool):
        raise ExhibitError(f'I05: the manifest records fetch_ran={manifest.get("fetch_ran")!r}; the pack '
                           f'needs the provenance flag as a boolean')

    # qa/ sits next to data_clean/; the report is found by name from the manifest's last day,
    # not by listing the folder
    report_path = (paths.require_in_lane(report) if report is not None
                   else clean_path.parent.parent / 'qa' / drv.report_name(manifest['last_day']))
    validation = read_validation(report_path, manifest)

    fonts = theme.register_fonts()
    if fonts.fallback and not allow_fallback:
        raise ExhibitError(f'I06: the IBM Plex faces are not installed, so this run would carry the '
                           f'mock caution. A shipping pack is never computed on fallback fonts.')

    hourly = gme_mgp.load_hourly(clean_path, expect_sha256=manifest['sha256'])
    daily = {zone: gme_mgp.daily_frame(hourly, zone) for zone in gme_mgp.ZONES}
    lengths = {zone: len(frame) for zone, frame in daily.items()}
    if len(set(lengths.values())) != 1:
        raise ExhibitError(f'I07: the zones do not share one length: {lengths}')
    firsts = {zone: frame.index[0].date().isoformat() for zone, frame in daily.items()}
    if len(set(firsts.values())) != 1:
        raise ExhibitError(f'I08: the zones do not share a first day: {firsts}')
    first_used = next(iter(firsts.values()))
    expected_first = (date.fromisoformat(manifest['first_day']) + timedelta(days=1)).isoformat()
    if first_used != expected_first:
        raise ExhibitError(f'I09: the daily frame starts at {first_used}; the adapter drops the first '
                           f'delivery day, so {expected_first} was expected')
    last_used = next(iter(daily.values())).index[-1].date().isoformat()
    if last_used != manifest['last_day']:
        raise ExhibitError(f'I10: the daily frame ends at {last_used}, the manifest at {manifest["last_day"]}')

    hero = hourly[hourly['zone'] == HERO_ZONE]
    rows_used = int(daily[HERO_ZONE]['n_hours'].sum())
    store = drv.store_census(store_dir if store_dir is not None
                             else paths.REPO_ROOT / 'applications' / 'data_raw' / 'gme')
    return {'clean_path': clean_path, 'manifest': manifest, 'validation': validation, 'fonts': fonts,
            'hourly': hourly, 'daily': daily, 'first_used': first_used, 'rows_used': rows_used,
            'store': store, 'expected_last_day': str(expected_last_day),
            'n_hourly_rows_hero': int(len(hero))}


# ------------------------------------------------------------------ compute
def window_mask(n: int, width: int, end: Optional[int] = None) -> np.ndarray:
    """A contiguous width-day mask whose block ends at index `end` (default: the last day).

    The observed week can be any 7 days inside the series, not only the tail, but it has to fit:
    a week needs width - 1 days before its end.
    """
    last = n - 1 if end is None else int(end)
    if not 0 <= last < n:
        raise ExhibitError(f'W01: the observed week ends at index {last}, outside 0..{n - 1}')
    if last - width + 1 < 0:
        raise ExhibitError(f'W02: a {width}-day week ending at index {last} starts before the series')
    mask = np.zeros(n, dtype=bool)
    mask[last - width + 1:last + 1] = True
    return mask


def _direct_by_end(values: np.ndarray, width: int) -> np.ndarray:
    """Every circular width-day window mean by end day, recomputed from scratch (gate 4's witness).

    Column indices are sorted ascending so the summation order matches a boolean mask's, which is
    what local_placement sums; the two agree bitwise, not just to 1e-12.
    """
    n = values.size
    idx = np.sort((np.arange(n)[:, None] - np.arange(int(width))[None, :]) % n, axis=1)
    return values[idx].mean(axis=1)


def place(values: np.ndarray, mask: np.ndarray, *, zone: str, stat: str, hero: bool, seed: int,
          end: Optional[int] = None, n_perm: int = N_PERM) -> Dict[str, Any]:
    """One zone and one statistic: exact placement, its gate, and the shuffle (headline zone only)."""
    out: Dict[str, Any] = {'zone': zone, 'stat': stat}
    local = placement.local_placement(values, mask)
    circ = inference.circular_rotation_pvalue(values, mask, method='exact', return_details=True)
    if circ['method'] != 'exact' or circ['n_used'] != values.size - 1:
        raise ReconciliationError(f'G0: {zone}/{stat}: the primitive took the {circ["method"]} path over '
                                  f'{circ["n_used"]} shifts, not the exact {values.size - 1}')
    diff = abs(local['p'] - circ['p'])
    # every circular window by end day: shift s ends the window on day (end + s) mod n and obs sits
    # at end. Same as np.append(null, obs) only when the week is the series' last
    last = values.size - 1 if end is None else int(end)
    placements = placement.placements_by_end(local['null'], local['obs'], last, values.size)
    direct = _direct_by_end(values, int(mask.sum()))                     # gate 4's witness
    diff4 = float(np.abs(placements - direct).max())
    out.update({'obs': float(local['obs']), 'rank': int(local['rank']), 'null': local['null'],
                'placements': placements, 'end': int(last),
                'gate_placements': {'name': 'placements_by_end_vs_direct', 'zone': zone,
                                    'stat': stat, 'max_abs_diff': diff4,
                                    'passed': bool(diff4 <= 1e-12)},
                'real_1in': float(values.size) / float(local['rank']),
                'p_exact': float(circ['p']), 'p_local': float(local['p']),
                'gate_exact': {'name': 'exact_p_local_vs_primitive', 'zone': zone, 'stat': stat,
                               'max_abs_diff': float(diff), 'passed': bool(diff <= 1e-12)},
                'call_exact': {'fn': 'circular_rotation_pvalue',
                               'params': {'method': 'exact', 'return_details': True},
                               'zone': zone, 'stat': stat, 'returns': dict(circ)}})
    if hero:
        local_shuffle = placement.shuffle_placement(values, mask, n_perm=n_perm, seed=seed)
        shuf = inference.block_permutation_pvalue(values, mask, block_len=BLOCK_LEN, n_perm=n_perm,
                                                  seed=seed, return_details=True)
        diff_s = abs(local_shuffle['p'] - shuf['p'])
        # the one-sided count shown on the image: shuffles at least as volatile as the observed week
        count = placement.upper_count(local_shuffle['means'], local['obs'])
        out.update({'shuffle_count': int(count),
                    'shuffle_1in': (float(n_perm) / count) if count else None,
                    'p_shuffle': float(shuf['p']), 'means': local_shuffle['means'],
                    'gate_shuffle': {'name': 'shuffle_p_local_vs_primitive', 'zone': zone, 'stat': stat,
                                     'max_abs_diff': float(diff_s), 'passed': bool(diff_s <= 1e-12)},
                    'call_shuffle': {'fn': 'block_permutation_pvalue',
                                     'params': {'block_len': BLOCK_LEN, 'n_perm': n_perm, 'seed': seed,
                                                'return_details': True},
                                     'zone': zone, 'stat': stat, 'returns': dict(shuf)}})
    return out


def compute(daily: Mapping[str, Any], hourly, *, width: int = WINDOW_DAYS,
            hero: str = HERO_ZONE, end: Optional[int] = None, seed: int,
            n_perm: int = N_PERM) -> Dict[str, Any]:
    """Every zone and statistic, with every reconciliation gate enforced before anything is kept.

    `end` indexes the observed week's last day; the default is the series' last day.
    """
    n_days = len(daily[hero])
    mask = window_mask(n_days, width, end)
    last = n_days - 1 if end is None else int(end)
    results: Dict[str, Dict[str, Any]] = {}
    gates: List[Dict[str, Any]] = []
    for zone in gme_mgp.ZONES:
        frame = daily[zone]
        results[zone] = {}
        for stat in STATS:
            values = frame[stat].to_numpy(dtype=float)
            placed = place(values, mask, zone=zone, stat=stat, hero=(zone == hero), seed=seed,
                           end=last, n_perm=n_perm)
            results[zone][stat] = placed
            gates.append(placed['gate_exact'])
            gates.append(placed['gate_placements'])
            if 'gate_shuffle' in placed:
                gates.append(placed['gate_shuffle'])
    failed = [g for g in gates if not g['passed']]
    if failed:
        raise ReconciliationError(
            'G1/G2/G4: a local enumeration did not reproduce the primitive, so no pack is written:\n  '
            + '\n  '.join(f'{g["name"]} {g["zone"]}/{g["stat"]}: max abs diff {g["max_abs_diff"]:.3e}'
                          for g in failed))
    out = {'results': results, 'gates': gates, 'n_days': int(n_days),
           'n_rotations': int(n_days - 1), 'mask': mask, 'n_perm': int(n_perm),
           'observed_end_pos': int(last)}
    out.update(swing_views(daily[hero], hourly, results[hero]['swing'], n_perm=n_perm,
                           end=last, width=width))
    return out


def _ceil10(v: float) -> int:
    return int(math.ceil(float(v) / 10.0) * 10)


def _floor10(v: float) -> int:
    return int(math.floor(float(v) / 10.0) * 10)


def swing_views(frame, hourly, swing: Mapping[str, Any], *, n_perm: int, end: int,
                width: int = WINDOW_DAYS) -> Dict[str, Any]:
    """Everything the image and caption need for the headline swing: week labels, year and quarter
    splits, the record day, the textbook curve, the tails axis and the price bars. Computed here so
    the render only draws.
    """
    index = frame.index
    placements, obs, means = swing['placements'], swing['obs'], swing['means']
    values = frame['swing'].to_numpy(dtype=float)
    n = len(index)
    first_pos = int(end) - int(width) + 1
    start_day, end_day = index[first_pos], index[int(end)]

    # splits are counted by the day the window ends on, which is its index in `placements`
    hit = placements >= obs
    years = np.array([int(d.year) for d in index])
    quarters = np.array([(int(d.month) - 1) // 3 for d in index])
    last_year = int(end_day.year)
    quarter = (int(end_day.month) - 1) // 3
    in_year, in_quarter = years == last_year, quarters == quarter

    # the record day: the observed week's widest (ties: the earliest), its rank among all n days
    # (1 = widest, ties by min), and the hours of its cheapest and dearest price (ties: earliest)
    top_pos = first_pos + int(np.argmax(values[first_pos:int(end) + 1]))
    top_day = index[top_pos]
    hero_hours = hourly[(hourly['zone'] == HERO_ZONE)
                        & (hourly['date_local'] == top_day)].sort_values('ora')
    prices = hero_hours['value'].to_numpy(dtype=float)
    oras = hero_hours['ora'].to_numpy(dtype=int)
    lo_i, hi_i = int(np.argmin(prices)), int(np.argmax(prices))
    if (abs(float(prices[lo_i]) - float(frame['min'].iloc[top_pos])) > 1e-9
            or abs(float(prices[hi_i]) - float(frame['max'].iloc[top_pos])) > 1e-9):
        raise ReconciliationError(f'G5: the hourly extremes of {top_day.date()} do not rebuild its '
                                  f'daily min and max; the callout would name the wrong hours')

    # the textbook curve, computed once here: the render smooths nothing
    kde = gaussian_kde(means, bw_method=KDE_RULE)
    x_lo = min(20, _floor10(min(float(placements.min()),
                                float(np.quantile(means, 0.0005))) - BIN_W))
    x_hi = max(180, _ceil10(float(placements.max()) + BIN_W),
               _ceil10(float(np.quantile(means, 0.9995))),
               _ceil10(x_lo + (float(obs) - x_lo) / NEEDLE_MAX_FRAC))
    grid = np.linspace(x_lo, x_hi, KDE_GRID)

    # price bars: the day's cheapest and dearest hour, so the bar is the statistic
    view = frame.iloc[-BARS_DAYS:]
    span = (view['max'] - view['min']).to_numpy(dtype=float)
    if float(np.abs(span - view['swing'].to_numpy(dtype=float)).max()) > 1e-9:
        raise ReconciliationError('G3: a price bar does not equal its swing; the bar would not be '
                                  'the statistic it claims to draw')
    lit_last = len(view) - 1 - (n - 1 - int(end))          # the week's last day, as a view slot
    lit_first = lit_last - int(width) + 1
    if lit_first < 0 or lit_last >= len(view):
        raise ExhibitError(f'W03: the observed week ending {end_day.date()} is outside the '
                           f'{len(view)}-day bars view; the asset could not light it')
    y_hi = max(330, _ceil10(1.06 * float(view['max'].max())))
    month_at = [i for i, d in enumerate(view.index) if int(d.day) == 1]
    return {'last_year': last_year,
            'rank_last_year': int(np.count_nonzero(hit & in_year)),
            'n_windows_last_year': int(np.count_nonzero(in_year)),
            'rank_same_quarter': int(np.count_nonzero(hit & in_quarter)),
            'n_windows_same_quarter': int(np.count_nonzero(in_quarter)),
            'quarter_label': QUARTER_LABELS[quarter],
            'observed_start': start_day.date().isoformat(),
            'observed_end': end_day.date().isoformat(),
            'week_label': week_label(start_day, end_day),
            'top_day': top_day.date().isoformat(), 'top_day_label': day_label(top_day),
            'top_day_rank': int((values > values[top_pos]).sum()) + 1,
            'top_day_swing': float(values[top_pos]),
            'top_day_min': float(frame['min'].iloc[top_pos]),
            'top_day_max': float(frame['max'].iloc[top_pos]),
            'top_day_min_hour': hour_label(int(oras[lo_i])),
            'top_day_max_hour': hour_label(int(oras[hi_i])),
            'bars_lit_first': int(lit_first), 'bars_lit_last': int(lit_last),
            'bars_top_day_slot': int(lit_last - (int(end) - top_pos)),
            'bars_days': int(len(view)),
            'kde_factor': float(kde.factor), 'grid': grid, 'density': kde(grid),
            'x_lo': int(x_lo), 'x_hi': int(x_hi),
            'bins': np.arange(x_lo, x_hi + BIN_W / 2, BIN_W),
            'x_ticks': [t for t in range(50, int(x_hi), 50) if t > x_lo],
            'view': view, 'y_hi': int(y_hi),
            'y_ticks': [t for t in range(100, int(y_hi), 100)],
            'month_at': month_at,
            'month_labels': [MONTHS[int(view.index[i].month) - 1] for i in month_at]}


# --------------------------------------------------------------------- pack
def _clean(value: Any) -> Any:
    """JSON-native value: numpy scalars unwrapped, a non-finite float stored as None.

    The canonical serialiser refuses NaN (a hash over a value that isn't equal to itself is no
    identity), so an abstained statistic is stored as None in numbers and calls alike.
    """
    if hasattr(value, 'item') and getattr(value, 'shape', None) == ():
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def build_pack(inputs: Mapping[str, Any], computed: Mapping[str, Any], *, seed: int,
               script_path: Path,
               scouting: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    canon = paths.load_framework_module('s3_canonical')
    manifest, store = inputs['manifest'], inputs['store']
    hero = computed['results'][HERO_ZONE]
    pack = xp.new_pack(POST_ID)

    xp.add_number(pack, 'n_days', computed['n_days'], cls='descriptive', display='int')
    xp.add_number(pack, 'n_rotations', computed['n_rotations'], cls='descriptive', display='int')
    abstained: List[str] = []
    for stat in STATS:
        placed = hero[stat]
        core = {'obs': ('f0', 'descriptive', placed.get('obs')),
                'rank': ('int', 'descriptive', placed.get('rank')),
                'real_1in': ('f0', 'descriptive', placed.get('real_1in')),
                'shuffle_count': ('int', 'test', placed.get('shuffle_count')),
                'p_exact': ('p3', 'test', placed.get('p_exact')),
                'p_shuffle': ('p3', 'test', placed.get('p_shuffle'))}
        for suffix, (display, cls, raw) in core.items():
            xp.add_number(pack, f'{stat}_{suffix}', _clean(raw), cls=cls, display=display)
        # kept out of `core` on purpose: a None here is a measured zero (no shuffle reached the
        # observation), which the asset states in its own words, not an abstention.
        # one hit: the ratio is exactly n_perm, and sf2 would print 99,999 as 100,000, more draws
        # than were taken. int prints it
        hits = placed.get('shuffle_count')
        xp.add_number(pack, f'{stat}_shuffle_1in', _clean(placed.get('shuffle_1in')), cls='test',
                      display='int' if hits == 1 else 'sf2')
        if any(pack['numbers'][f'{stat}_{s}'] is None for s in core):
            abstained.append(stat)                           # one caution per statistic, not per value
    for key, source, display in (('swing_rank_last_year', 'rank_last_year', 'int'),
                                 ('n_windows_last_year', 'n_windows_last_year', 'int'),
                                 ('swing_rank_same_quarter', 'rank_same_quarter', 'int'),
                                 ('n_windows_same_quarter', 'n_windows_same_quarter', 'int'),
                                 ('swing_top_day_rank', 'top_day_rank', 'int'),
                                 ('swing_top_day_swing', 'top_day_swing', 'f0'),
                                 ('swing_top_day_min', 'top_day_min', 'f0'),
                                 ('swing_top_day_max', 'top_day_max', 'f0')):
        xp.add_number(pack, key, _clean(computed[source]), cls='descriptive', display=display)

    # every value is an int or a str (the schema refuses floats in params); these are records of
    # what was computed, not values shown anywhere, so the two real numbers are stored as repr
    pack['params'] = {'window_days': WINDOW_DAYS, 'first_day_used': inputs['first_used'],
                      'n_perm': int(computed['n_perm']), 'block_len': BLOCK_LEN,
                      'since_year': SINCE_YEAR, 'tb_hours': gme_mgp.TB_HOURS,
                      'zone_hero': HERO_ZONE,
                      'expected_last_delivery_day': inputs['expected_last_day'],
                      'kde_rule': KDE_RULE, 'kde_factor': repr(computed['kde_factor']),
                      'kde_grid': KDE_GRID, 'tails_x_lo': computed['x_lo'],
                      'tails_x_hi': computed['x_hi'], 'tails_bin_width': int(BIN_W),
                      'needle_max_frac': repr(NEEDLE_MAX_FRAC),
                      'bars_days': int(computed['bars_days']),
                      'bars_y_hi': computed['y_hi'],
                      # the observed week
                      'observed_start': computed['observed_start'],
                      'observed_end': computed['observed_end'],
                      'week_label': computed['week_label'],
                      'quarter_label': computed['quarter_label'],
                      'swing_top_day': computed['top_day'],
                      'swing_top_day_label': computed['top_day_label'],
                      'swing_top_day_min_hour': computed['top_day_min_hour'],
                      'swing_top_day_max_hour': computed['top_day_max_hour'],
                      'bars_lit_first': int(computed['bars_lit_first']),
                      'bars_lit_last': int(computed['bars_lit_last']),
                      'bars_top_day_slot': int(computed['bars_top_day_slot'])}
    months = sorted(store['months'])
    pack['data'] = {
        'dataset_id': 'gme_mgp_hourly', 'adapter': 'gme_mgp',
        'source_files': [{'path': paths.lane_relative(inputs['clean_path']), 'sha256': manifest['sha256']}],
        'window': list(manifest['window']), 'last_delivery_day': manifest['last_day'],
        'derived_utc': manifest['derived_utc'],
        'raw_store': {'path': 'applications/data_raw/gme', 'months': months,
                      'partial': [m for m in months if store['months'][m] != 'complete'],
                      'n_files': int(store['n_zip_files']), 'fetch_ran': bool(manifest['fetch_ran'])},
        'granularity': 'H1', 'units': gme_mgp.UNITS, 'series': [HERO_ZONE],
        'rows_used': int(inputs['rows_used']), 'structural_notes': list(STRUCTURAL_NOTES),
        'validation': dict(inputs['validation'])}
    if scouting is not None:
        # the scouting run picked this week; read only to hash it, the numbers are recomputed here
        pinned = paths.require_in_lane(scouting)
        pack['data']['scouting'] = {'path': paths.lane_relative(pinned),
                                    'sha256': canon.sha256_file(pinned)}

    mp4: Dict[str, Any] = {'ffmpeg': None, 'version': None, 'source': 'imageio-ffmpeg'}
    try:
        import imageio_ffmpeg
        mp4.update({'ffmpeg': str(imageio_ffmpeg.get_ffmpeg_exe()),
                    'version': str(imageio_ffmpeg.get_ffmpeg_version())})
    except Exception:                                        # no encoder: the static asset still ships
        pass
    mp4.update(theme.MP4)
    # the animation timeline travels with the pack; the render refuses a pack built under another
    # pacing rather than writing a wrong code.mp4
    mp4['phases'] = [list(phase) for phase in theme.MP4_PHASES]
    pack['code'] = {'exhibit_script_sha256': canon.sha256_file(script_path),
                    'framework_modules': paths.framework_pins(['s22_inference', 's3_canonical']),
                    'acquisition_modules': paths.acquisition_pins(),
                    'fonts': inputs['fonts'].pack_record(),
                    'theme': {'ground': 'dark', 'thread': 'energy'},
                    'seed': int(seed), 'mp4': mp4}

    calls: List[Dict[str, Any]] = []
    for zone in gme_mgp.ZONES:
        for stat in STATS:
            placed = computed['results'][zone][stat]
            calls.append(_clean(placed['call_exact']))
            if 'call_shuffle' in placed:
                calls.append(_clean(placed['call_shuffle']))
    pack['calls'] = calls

    swing = np.asarray(daily_swing(inputs), dtype=float)
    frame = inputs['daily'][HERO_ZONE]
    pack['axes'] = {
        # month labels are categorical, so this block carries no display code
        'bars_x': {'ticks': list(computed['month_at']), 'labels': list(computed['month_labels'])},
        'bars_y': xp.axis_block(computed['y_ticks'], 'eur0'),
        'tails_x': xp.axis_block(computed['x_ticks'], 'eur0')}

    arrays: Dict[str, np.ndarray] = {
        'daily_swing': swing,
        'swing_placements': np.asarray(hero['swing']['placements'], dtype=float),
        'sud_daily_min': frame['min'].to_numpy(dtype=float),
        'sud_daily_max': frame['max'].to_numpy(dtype=float),
        'tails_grid': np.asarray(computed['grid'], dtype=float),
        'swing_shuffle_density': np.asarray(computed['density'], dtype=float),
        'tails_bin_edges': np.asarray(computed['bins'], dtype=float)}
    for stat in STATS:
        placed = hero[stat]
        arrays[f'{stat}_null_rotations'] = np.asarray(placed['null'], dtype=float)
        if 'means' in placed:
            arrays[f'{stat}_shuffle_means'] = np.asarray(placed['means'], dtype=float)

    pack['zone_table'] = {
        zone: {stat: {'rank': _clean(computed['results'][zone][stat].get('rank')),
                      'p_exact': _clean(computed['results'][zone][stat].get('p_exact')),
                      'obs': _clean(computed['results'][zone][stat].get('obs'))}
               for stat in STATS}
        for zone in gme_mgp.ZONES}
    pack['reconciliation'] = {
        'gates': [_clean(g) for g in computed['gates']],
        'notes': ['No reconciliation with an earlier artifact is claimed: the earlier note printed no '
                  'window placement.',
                  'The 8-hour spread index here is the raw top-eight minus bottom-eight mean, a '
                  'different object from the efficiency-scaled index of that note.',
                  'That note derives its own clean file under its own window; it is neither read nor '
                  'compared here.']}

    if manifest['last_day'] < inputs['expected_last_day']:
        xp.add_caution(pack, 'stale_data',
                       f'Data end {manifest["last_day"]}: the latest published delivery day was not '
                       f'available at compute time.')
    for stat in abstained:
        xp.add_caution(pack, f'abstain_{stat}',
                       f'{STAT_LABELS[stat]}: the placement returned no value, so the number is withheld.')
    if inputs['fonts'].fallback:
        xp.add_caution(pack, 'mock',
                       f'Mock render: numbers are from a stale window ending {manifest["last_day"]}.')
    return pack, arrays


def daily_swing(inputs: Mapping[str, Any]) -> np.ndarray:
    return inputs['daily'][HERO_ZONE]['swing'].to_numpy(dtype=float)


def write_outputs(pack: Dict[str, Any], arrays: Mapping[str, np.ndarray],
                  out_path) -> Tuple[str, Dict[str, Any]]:
    """Write the arrays, pin them, write the pack, then read it back the way a render will.

    Returns (pack_hash, the pack as shipped). The caption is written from the second: write_pack
    hashes a normalised copy, so the object in memory has no pack_hash, and the caption has to
    quote the hash of the file that actually landed.
    """
    canon = paths.load_framework_module('s3_canonical')
    target = paths.require_in_lane(out_path)
    array_dir = target.parent / 'arrays'
    array_dir.mkdir(parents=True, exist_ok=True)
    pins: Dict[str, Any] = {}
    for name, values in arrays.items():
        data = np.ascontiguousarray(values, dtype=np.float64)
        path = array_dir / f'{name}.npy'
        np.save(path, data, allow_pickle=False)
        pins[name] = {'path': path.relative_to(target.parent).as_posix(),
                      'sha256': canon.sha256_file(path), 'shape': list(data.shape), 'dtype': 'float64'}
    pack['arrays'] = pins
    digest = xp.write_pack(target, pack, cautions_declared=CAUTIONS, overwrite=True)
    shipped = xp.load_pack(target, verify_files=True, cautions_declared=CAUTIONS)   # write-back check
    return digest, shipped


# ------------------------------------------------------------------ caption
def write_caption(pack: Mapping[str, Any], path) -> Path:
    """caption.md: the numbers block, the scouting pin and caption lines 2, 3 and 4.

    The final caption is written from this file; it's the numbers block, not a draft of the post.
    """
    target = paths.require_in_lane(path)
    numbers, display, klass = pack['numbers'], pack['display'], pack['class']
    shown = {key: xp.display_text(numbers[key], display[key]) for key in numbers}
    params = pack['params']
    last_year = params['observed_end'][:4]          # the year of params.observed_end
    n_perm_shown = xp.display_text(params['n_perm'], 'int')

    if numbers['swing_shuffle_1in'] is None:                 # the measured-zero branch
        line2 = (f'Since {params["since_year"]}, 1 in {shown["swing_real_1in"]} seven-day windows '
                 f'moved at least this much ({shown["swing_rank"]} of {shown["n_days"]}); none of '
                 f'{n_perm_shown} textbook shuffles gets that far.')
    else:
        line2 = (f'Since {params["since_year"]}, 1 in {shown["swing_real_1in"]} seven-day windows '
                 f'moved at least this much ({shown["swing_rank"]} of {shown["n_days"]}); a '
                 f'textbook shuffle of days calls it 1 in {shown["swing_shuffle_1in"]}.')
    line3 = (f'Among windows ending {params["quarter_label"]}, it ranks '
             f'{shown["swing_rank_same_quarter"]} of {shown["n_windows_same_quarter"]}; '
             f'{shown["swing_rank_last_year"]} of the {shown["swing_rank"]} windows at least as '
             f'volatile end in {last_year}.')
    # caption line 4 exists only when the observed week holds the widest day of the whole series
    line4 = (f'{params["swing_top_day_label"]} was the widest day since {params["since_year"]}: '
             f'€{shown["swing_top_day_min"]}/MWh at {params["swing_top_day_min_hour"]}, '
             f'€{shown["swing_top_day_max"]}/MWh at {params["swing_top_day_max_hour"]}.'
             ) if numbers['swing_top_day_rank'] == 1 else None

    lines = [f'# {pack["post_id"]} · caption numbers', '',
             'Generated by the exhibit from the pack. Every number below is `numbers.<key>` rendered '
             'through the display conventions; nothing here is typed by hand.', '',
             f'Observed week: **{params["week_label"]}** '
             f'({params["observed_start"]} to {params["observed_end"]}).', '',
             '| pack key | displayed | class |', '|---|---|---|']
    lines += [f'| `{key}` | {shown[key]} | {klass[key]} |' for key in sorted(numbers)]
    lines += ['', '## Scouting pin', '']
    scouting = (pack.get('data') or {}).get('scouting')
    if scouting:
        lines += [f'The week was chosen from `{scouting["path"]}`, pinned at '
                  f'`{scouting["sha256"]}`. Its candidate-week values are the expected '
                  f'values; one caption line cites its shipping-week row.']
    else:
        lines += ['(none recorded: the exhibit was run without `--scouting`.)']
    lines += ['', '## Caption line 2', '', line2,
              '', '## Caption line 3', '', line3]
    lines += ['', '## Caption line 4 (only at record-day rank 1)', '',
              line4 if line4 else
              f'(omitted: the widest day of this week ranks '
              f'{shown["swing_top_day_rank"]}, not 1.)']
    lines += ['', '## Caption slot map', '',
              '| slot | pack key | displayed |', '|---|---|---|']
    slot_map = [('<swing_obs>', 'swing_obs'), ('<swing_real_1in>', 'swing_real_1in'),
                ('<swing_shuffle_1in>', 'swing_shuffle_1in'), ('<swing_rank>', 'swing_rank'),
                ('<n_days>', 'n_days'), ('<swing_rank_last_year>', 'swing_rank_last_year'),
                ('<swing_rank_same_quarter>', 'swing_rank_same_quarter'),
                ('<n_windows_same_quarter>', 'n_windows_same_quarter'),
                ('<swing_top_day_swing>', 'swing_top_day_swing'),
                ('<swing_top_day_min>', 'swing_top_day_min'),
                ('<swing_top_day_max>', 'swing_top_day_max'),
                ('<tb8_real_1in>', 'tb8_real_1in')]
    lines += [f'| `{slot}` | `{key}` | {shown[key]} |' for slot, key in slot_map]
    lines += [f'| `<{name}>` | `params.{name}` | {params[name]} |'
              for name in ('week_label', 'quarter_label', 'swing_top_day_label',
                           'swing_top_day_min_hour', 'swing_top_day_max_hour', 'since_year')]
    lines += [f'| `<n_perm>` | `params.n_perm` | {n_perm_shown} |',
              f'| `<last_year>` | `params.observed_end` | {last_year} |']
    lines += ['', f'Pack hash: `{pack["pack_hash"]}`', '']
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(lines), encoding='utf-8')
    return target


# --------------------------------------------------------------------- main
def _print_report(pack: Mapping[str, Any], computed: Mapping[str, Any], digest: str) -> None:
    numbers, display = pack['numbers'], pack['display']
    print('\n--- numbers (as they will appear)')
    for key in sorted(numbers):
        print(f'  {key:<24} {xp.display_text(numbers[key], display[key]):>12}   [{pack["class"][key]}]')
    pr = pack['params']
    print(f'\n--- observed week: {pr["week_label"]} ({pr["observed_start"]} to {pr["observed_end"]}) · '
          f'bars slots {pr["bars_lit_first"]}-{pr["bars_lit_last"]}, record slot {pr["bars_top_day_slot"]}')
    print(f'  quarter split : {numbers["swing_rank_same_quarter"]} of {numbers["n_windows_same_quarter"]} '
          f'windows ending {pr["quarter_label"]}')
    print(f'  year split    : {numbers["swing_rank_last_year"]} of {numbers["n_windows_last_year"]} '
          f'windows ending {pr["observed_end"][:4]}')
    print(f'  record day    : {pr["swing_top_day_label"]} ({pr["swing_top_day"]}), rank {numbers["swing_top_day_rank"]} · '
          f'swing {numbers["swing_top_day_swing"]} · min {numbers["swing_top_day_min"]} at {pr["swing_top_day_min_hour"]} · '
          f'max {numbers["swing_top_day_max"]} at {pr["swing_top_day_max_hour"]}')
    print('\n--- gate 1: local exact enumeration vs the primitive')
    print(f'  {"zone":<6} {"statistic":<14} {"max abs diff":>14}  passed')
    for gate in computed['gates']:
        if gate['name'] == 'exact_p_local_vs_primitive':
            print(f'  {gate["zone"]:<6} {gate["stat"]:<14} {gate["max_abs_diff"]:>14.3e}  {gate["passed"]}')
    print('\n--- gate 4: placements by end day vs a direct recomputation')
    print(f'  {"zone":<6} {"statistic":<14} {"max abs diff":>14}  passed')
    for gate in computed['gates']:
        if gate['name'] == 'placements_by_end_vs_direct':
            print(f'  {gate["zone"]:<6} {gate["stat"]:<14} {gate["max_abs_diff"]:>14.3e}  {gate["passed"]}')
    print('\n--- gate 2: local seeded shuffle vs the primitive (hero zone)')
    print(f'  {"zone":<6} {"statistic":<14} {"max abs diff":>14}  passed')
    for gate in computed['gates']:
        if gate['name'] == 'shuffle_p_local_vs_primitive':
            print(f'  {gate["zone"]:<6} {gate["stat"]:<14} {gate["max_abs_diff"]:>14.3e}  {gate["passed"]}')
    print('\n--- zone table (full precision, pack only)')
    print(f'  {"zone":<6} ' + ' '.join(f'{stat + " rank":>16} {stat + " p_exact":>18}' for stat in STATS))
    for zone, row in pack['zone_table'].items():
        cells = []
        for stat in STATS:
            rank, p = row[stat]['rank'], row[stat]['p_exact']
            cells.append(f'{rank if rank is not None else "-":>16} '
                         f'{p if p is not None else "-":>18}')
        print(f'  {zone:<6} ' + ' '.join(cells))
    print('\n--- cautions')
    for caution in pack['cautions'] or []:
        print(f'  {caution["key"]}: {caution["text"]}')
    if not pack['cautions']:
        print('  (none)')
    print(f'\npack hash: {digest}')


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Compute the Q01 exhibit pack.')
    parser.add_argument('--clean', required=True, help='the clean file to compute on')
    parser.add_argument('--expected-last-day', required=True, help='from the Step 0 print')
    parser.add_argument('--out', default=str(Path(__file__).resolve().parent / 'exhibit_pack.json'))
    parser.add_argument('--observed-end', default=None,
                        help='YYYY-MM-DD, the LAST day of the observed week; default: the series last day')
    parser.add_argument('--scouting', default=None,
                        help='the scouting JSON that chose the week; pinned by sha256, read only to hash')
    parser.add_argument('--report', default=None, help='override the validation report path')
    parser.add_argument('--raw-dir', default=None, help='override the shared raw store (tests)')
    parser.add_argument('--allow-fallback-fonts', action='store_true',
                        help='smoke only: adds the mock caution')
    args = parser.parse_args(argv)

    now = drv.rome_now()
    print(f'Rome time now: {now:%Y-%m-%d %H:%M:%S %Z} · '
          f'expected last delivery day: {drv.expected_last_delivery_day(now)} '
          f'(taken from the command line: {args.expected_last_day})')
    try:
        inputs = load_inputs(args.clean, args.expected_last_day,
                             allow_fallback=args.allow_fallback_fonts, report=args.report,
                             store_dir=args.raw_dir)
    except ValidationGateError as exc:
        print(f'REFUSED (validation gate): {exc}')
        return EXIT_VALIDATION
    except ExhibitError as exc:
        if str(exc).startswith('I06'):
            print(f'REFUSED (fonts): {exc}')
            return EXIT_FONTS
        print(f'REFUSED (input): {exc}')
        return EXIT_VALIDATION

    manifest = inputs['manifest']
    seed = int(manifest['last_day'].replace('-', ''))
    print(f'clean file : {paths.lane_relative(inputs["clean_path"])} @ {manifest["sha256"][:12]}')
    print(f'window     : {manifest["window"][0]} .. {manifest["window"][1]} '
          f'({manifest["rows"]} rows, last delivery day {manifest["last_day"]})')
    print(f'validation : {inputs["validation"]["overall"]} · {inputs["validation"]["report"]}')
    print(f'seed       : {seed}')

    index = inputs['daily'][HERO_ZONE].index
    end_pos = None
    if args.observed_end is not None:
        wanted = date.fromisoformat(args.observed_end)
        matches = [i for i, d in enumerate(index) if d.date() == wanted]
        if not matches:
            print(f'REFUSED (input): W00: {wanted} is not a delivery day in this series '
                  f'({index[0].date()} .. {index[-1].date()})')
            return EXIT_VALIDATION
        end_pos = int(matches[0])
    shown_end = index[-1 if end_pos is None else end_pos]
    default_note = ' (default: the last day of the series)' if end_pos is None else ''
    print(f'observed   : week ending {shown_end.date()}{default_note}')
    started = time.perf_counter()
    try:
        computed = compute(inputs['daily'], inputs['hourly'], seed=seed, end=end_pos)
    except ReconciliationError as exc:
        print(f'REFUSED (reconciliation): {exc}')
        return EXIT_RECONCILIATION
    except ExhibitError as exc:
        print(f'REFUSED (observed week): {exc}')
        return EXIT_VALIDATION

    elapsed = time.perf_counter() - started
    pack, arrays = build_pack(inputs, computed, seed=seed, script_path=Path(__file__).resolve(),
                              scouting=args.scouting)
    digest, shipped = write_outputs(pack, arrays, args.out)
    caption = write_caption(shipped, Path(args.out).resolve().parent / 'caption.md')
    _print_report(shipped, computed, digest)
    print(f'pack       : {paths.lane_relative(Path(args.out))}')
    print(f'caption    : {paths.lane_relative(caption)}')
    print(f'arrays     : {", ".join(sorted(pack["arrays"]))}')
    print(f'compute    : {elapsed:.1f} s for {computed["n_perm"]:,} shuffles x 3 statistics '
          f'and {len(computed["gates"])} reconciliation gates')
    return 0


if __name__ == '__main__':
    sys.exit(main())
