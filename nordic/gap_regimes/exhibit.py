"""Imbalance price against day-ahead price, by regime (compute only).

Reads the two clean files (15-minute imbalance prices for SE3, SE4, DK1, NO2 and FI; day-ahead
prices for the four Energinet areas), gates every input, computes the statistics, runs the
reconciliation gates R-1..R-7 and writes exhibit_pack.json with its arrays. Nothing is drawn here.

Order: input gates (I01-I16: files, manifests, sha pins, name rule, snapshot pins, spec pin,
fonts, adapters), validation gate (V10-V16: both reports GREEN and about these files), the seed
(last delivery day as YYYYMMDD), panels and the gates that need no statistic (R-1, R-3, R-4, R-6,
R-7), statistics and framework calls, R-2, build_pack, then write_outputs (R-5 in memory, arrays
pinned, pack validated, written, read back).

Framework calls: moment_validity (defaults), stationary_bootstrap_ci, wilson_interval
(s22_inference), block_length_floored (s3_trade_inference), the canonical hasher (s3_canonical);
scipy.stats.t.fit gives df_point on the demeaned series.

Exit codes: 0 written; 3 input, adapter, validation or text refusal; 4 reconciliation gate or pack
refusal; 5 fonts. Run with -B:
  python -B exhibit.py --brief-sha <sha256 of the spec file>
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse                                             # noqa: E402
import hashlib                                              # noqa: E402
import io                                                   # noqa: E402
import json                                                 # noqa: E402
import math                                                 # noqa: E402
import time                                                 # noqa: E402
from datetime import timedelta                              # noqa: E402
from pathlib import Path                                    # noqa: E402
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple   # noqa: E402

LANE_ROOT = Path(__file__).resolve().parents[1]
if str(LANE_ROOT) not in sys.path:
    sys.path.insert(0, str(LANE_ROOT))

import numpy as np                                          # noqa: E402
import pandas as pd                                         # noqa: E402

from common import paths                                    # noqa: E402
from common import calendar_nordic as cal                   # noqa: E402
from common import derive_clean_nordic as drv               # noqa: E402
from common.adapters import AdapterError, energinet_da, esett_sbp   # noqa: E402

xp = paths.kit_module('exhibit_pack')
voice_lint = paths.kit_module('voice_lint')
theme = paths.theme
canon = paths.load_framework_module('s3_canonical')
inference = paths.load_framework_module('s22_inference')
trade = paths.load_framework_module('s3_trade_inference')
FRAMEWORK = ('s22_inference', 's3_canonical', 's3_trade_inference')

POST_ID = 'N01_gap_regimes'
ZONES = cal.ZONES                                           # SE3, SE4, DK1, NO2, FI
IMAGE_ZONES = cal.ENERGINET_ZONES                           # the four zones on the images
HERO_ZONES = ('SE3', 'SE4', 'DK1')
REGIMES = cal.REGIMES                                       # R1, R2, R3 (the transition is reported, excluded)
PERIOD_LABELS = tuple(name for _, name in cal.BOUNDARIES)   # R1, transition, R2, R3 (codes 0..3)
REPS = 4999
CI_LEVEL = 0.95
R1_TOL = 0.011
SHARE_MIN = 0.999
R2_SOFT = 2.0
R2_STOP = 5.0
R5_TOL = 1e-12
QUANTILE_METHOD = 'linear'
E2_PEAK_MIN = 2.0                                           # EUR/MWh
E2_ZONES_MIN = 2
CLIFFS = (1, 2, 4)
REQUIRED_GATES = ('R-1', 'R-2', 'R-3', 'R-4', 'R-5', 'R-6', 'R-7')
# first exploratory run, kept as a ballpark for R-2: (R1, R2, R3) mean |gap|, EUR/MWh
BALLPARK: Dict[str, Tuple[float, float, float]] = {'SE3': (14.9, 44.4, 37.7), 'SE4': (19.4, 50.6, 43.7),
                                                   'FI': (41.0, 65.7, 40.1), 'DK1': (25.5, 70.8, 46.8),
                                                   'NO2': (9.4, 12.8, 10.4)}
BALLPARK_TRANSITION: Dict[str, float] = {'SE3': 89.0, 'SE4': 104.0, 'FI': 115.0, 'DK1': 106.0}
# names to keep out of every public string
FORBIDDEN_NAMES = ()
# the only strings allowed into the pack as cautions
CAUTIONS: Dict[str, str] = {
    'e1_resolution': "Hourly averages, so one resolution before and after 19 Mar 2025. Prices from 19 Mar to 7 Dec "
                     "2025 carry the TSOs' manual corrections. Descriptive, no test.",
    'e3_tails': 'Tail index on hourly averages per regime; 15-minute tails are heavier. Bootstrap interval on the '
                'index. The point is descriptive, the interval a test.',
    'stale_data': 'Data end 30 Sep 2026 by choice; later days may still be preliminary at the source.',
    'moment_delicensed': 'The regime mean of the absolute gap: the tail index sits at the variance cliff, so its '
                         'interval is stated with caution.',
    'abstain_*': '<stat_label>: the primitive returned no value, so the number is withheld.',
}
CAUTION_ON_ASSET = {'e1_resolution': 'E1', 'e3_tails': 'E3', 'stale_data': None, 'moment_delicensed': None,
                    'abstain_*': None}
ABSTAIN_LABELS: Dict[str, str] = {
    'nu': 'Tail index', 'nu_ci_lo': 'Tail index interval, lower end', 'nu_ci_hi': 'Tail index interval, upper end',
    'nu15': '15-minute tail index', 'nu15_ci_lo': '15-minute tail index interval, lower end',
    'nu15_ci_hi': '15-minute tail index interval, upper end',
    'nu_abs': 'Tail index of the absolute gap', 'nu_abs_ci_lo': 'Absolute-gap tail index interval, lower end',
    'nu_abs_ci_hi': 'Absolute-gap tail index interval, upper end',
    'below_2': 'Interval below the variance cliff', 'below_4': 'Interval below the stability cliff',
    'below15_2': '15-minute interval below the variance cliff', 'below15_4': '15-minute interval below the stability cliff',
    'gap_abs_r3_ci_lo': 'Current-regime interval, lower end', 'gap_abs_r3_ci_hi': 'Current-regime interval, upper end',
    'gap15_peak_share_ci_lo': 'Peak-quarter interval, lower end', 'gap15_peak_share_ci_hi': 'Peak-quarter interval, upper end',
    'regime_ratio': 'Regime ratio', 'gap15_over_hourly': '15-minute to hourly ratio',
}
for _key, _template in CAUTIONS.items():
    voice_lint.assert_voice(_template, names=FORBIDDEN_NAMES, where=f'caution {_key}')
for _label in ABSTAIN_LABELS.values():
    voice_lint.assert_voice(_label, names=FORBIDDEN_NAMES, where='abstain label')

EXIT_VALIDATION = 3
EXIT_RECONCILIATION = 4
EXIT_FONTS = 5
BRIEF = LANE_ROOT / 'gap_regimes' / 'brief.md'


class ExhibitError(RuntimeError):
    """An input refused before any statistic (I.. tags)."""


class ValidationGateError(ExhibitError):
    """A clean file's validation report is missing, not GREEN, or about another file (V.. tags)."""


class ReconciliationError(RuntimeError):
    """A reconciliation gate failed (R-..), or a number could not be packed (A01)."""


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


def _iso(t) -> str:
    return pd.Timestamp(t).strftime('%Y-%m-%dT%H:%M:%SZ')


# ------------------------------------------------------------------ input gates
def _pinned(path, stem: str, tag: str) -> Tuple[Path, Dict[str, Any]]:
    """A clean file with its manifest, its sha256 pin and its name rule (I01-I05)."""
    target = paths.require_in_lane(path)
    manifest_path = target.with_name(target.name + drv.MANIFEST_SUFFIX)
    if not target.is_file():
        raise ExhibitError(f'I01: no {tag} clean file at {paths.lane_relative(target)}')
    if not manifest_path.is_file():
        raise ExhibitError(f'I02: the {tag} clean file has no sidecar manifest: {manifest_path.name}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    actual = canon.sha256_file(target)
    if actual != manifest['sha256']:
        raise ExhibitError(f'I03: {target.name} hashes to {actual[:12]} but its manifest pins {manifest["sha256"][:12]}')
    if target.name != drv.out_name(stem, *manifest['window']):
        raise ExhibitError(f'I04: {target.name} breaks the name rule for the window {manifest["window"]}')
    if not isinstance(manifest.get('fetch_ran'), bool):
        raise ExhibitError(f'I05: the {tag} manifest records fetch_ran={manifest.get("fetch_ran")!r}; the pack needs a '
                           f'boolean')
    return target, manifest


def _report_lines(report_path: Path) -> List[str]:
    if not report_path.is_file():
        raise ValidationGateError(f'V10: no validation report at {paths.lane_relative(report_path)}; derive the clean '
                                  f'file before computing on it')
    return [line.strip() for line in report_path.read_text(encoding='utf-8').splitlines()]


def read_validation(report_path: Path, manifest: Mapping[str, Any], tag: str) -> Dict[str, Any]:
    """The validation gate: GREEN, and about this file's window, rows, zone census and snapshot count."""
    lines = _report_lines(report_path)
    overall = next((m.group(1) for m in map(drv.OVERALL_LINE_RE.match, lines) if m), None)
    window = next((m for m in map(drv.WINDOW_LINE_RE.match, lines) if m), None)
    zone_rows = next((m.group(1) for m in map(drv.ZONE_ROWS_RE.match, lines) if m), None)
    if overall != 'GREEN':
        raise ValidationGateError(f'V11: the {tag} report says {overall!r}, not GREEN')
    if window is None or zone_rows is None:
        raise ValidationGateError(f'V12: the {tag} report carries no Window or Zone rows line to check')
    first, last, n_snap, rows, n_zones = window.groups()
    if [first, last] != list(manifest['window']):
        raise ValidationGateError(f'V13: the {tag} report spans {first}..{last}, the file declares {manifest["window"]}')
    if int(rows) != int(manifest['rows']):
        raise ValidationGateError(f'V14: the {tag} report counts {rows} rows, the file holds {manifest["rows"]}')
    census = {z: int(n) for z, n in (part.split() for part in zone_rows.split(' · '))}
    if census != {k: int(v) for k, v in manifest['zone_census'].items()} or int(n_zones) != len(census):
        raise ValidationGateError(f'V15: the {tag} report\'s zone rows {census} differ from the manifest '
                                  f'{manifest["zone_census"]}')
    if int(n_snap) != len(manifest['snapshots']):
        raise ValidationGateError(f'V16: the {tag} report parsed {n_snap} snapshot files, the manifest pins '
                                  f'{len(manifest["snapshots"])}')
    if canon.sha256_file(report_path) != manifest['validation']['sha256']:
        raise ValidationGateError(f'V16: the {tag} report no longer hashes to the verdict its manifest recorded')
    return {'report': paths.lane_relative(report_path), 'sha256': canon.sha256_file(report_path), 'overall': 'GREEN'}


def load_inputs(imbalance=None, dayahead=None, *, brief_sha: Optional[str], brief=None,
                imb_report=None, da_report=None) -> Dict[str, Any]:
    """Resolve and gate every input, in order, before a single statistic is computed."""
    imb_path, imb_m = _pinned(imbalance or paths.DATA_CLEAN / drv.out_name(drv.IMB_STEM), drv.IMB_STEM, 'imbalance')
    da_path, da_m = _pinned(dayahead or paths.DATA_CLEAN / drv.out_name(drv.DA_STEM), drv.DA_STEM, 'day-ahead')
    if imb_m['last_day'] != da_m['last_day'] or imb_m['window'] != da_m['window']:
        raise ExhibitError(f'I12: the two clean files declare different windows: {imb_m["window"]} / {da_m["window"]}')
    snapshots = {}
    for tag, m, source in (('imbalance', imb_m, 'esett'), ('day-ahead', da_m, 'energinet')):
        for s in m['snapshots']:
            try:
                pinned = drv.pinned_snapshot(paths.REPO_ROOT / s['path'], source)
            except (drv.DeriveError, drv.RawStoreContainmentError) as exc:
                raise ExhibitError(f'I16: a {tag} snapshot fails its pin: {exc}') from exc
            if pinned['sha256'] != s['sha256'] or pinned['manifest_sha256'] != s['manifest_sha256']:
                raise ExhibitError(f'I16: {s["name"]} no longer matches the hash its clean file recorded')
        snapshots[source] = [dict(s) for s in m['snapshots']]
    validation = read_validation(paths.require_in_lane(imb_report) if imb_report else
                                 paths.LANE_ROOT / 'qa' / drv.report_name(drv.IMB_STEM, *imb_m['window']), imb_m, 'imbalance')
    validation_da = read_validation(paths.require_in_lane(da_report) if da_report else
                                    paths.LANE_ROOT / 'qa' / drv.report_name(drv.DA_STEM, *da_m['window']), da_m, 'day-ahead')
    brief_path = paths.require_in_lane(brief if brief is not None else BRIEF)
    if not brief_path.is_file():
        raise ExhibitError(f'I15: no brief at {paths.lane_relative(brief_path)}')
    brief_actual = canon.sha256_file(brief_path)
    if brief_sha is not None and brief_actual != brief_sha:
        raise ExhibitError(f'I15: the brief hashes to {brief_actual[:12]}, the run was pinned to {brief_sha[:12]}')
    fonts = theme.register_fonts()
    if fonts.fallback:
        raise ExhibitError('I06: the IBM Plex faces are not installed; a shipping pack is never computed on fallback fonts')
    imb = esett_sbp.load_imbalance(imb_path, expect_sha256=imb_m['sha256'])
    da = energinet_da.load_dayahead(da_path, expect_sha256=da_m['sha256'])
    counts = imb.groupby('zone').size()
    if counts.nunique() != 1:
        raise ExhibitError(f'I07: the zones do not share one row count: {counts.to_dict()}')
    for tag, frame, m in (('imbalance', imb, imb_m), ('day-ahead', da, da_m)):
        if _iso(frame.index.min()) != m['first_ts'] or _iso(frame.index.max()) != m['last_ts']:
            raise ExhibitError(f'I09: the {tag} frame spans {_iso(frame.index.min())}..{_iso(frame.index.max())}, the '
                               f'manifest {m["first_ts"]}..{m["last_ts"]}')
    return {'imb_path': imb_path, 'imb_manifest': imb_m, 'da_path': da_path, 'da_manifest': da_m,
            'validation': validation, 'validation_dayahead': validation_da, 'snapshots': snapshots,
            'brief_path': brief_path, 'brief_sha': brief_actual, 'fonts': fonts, 'imb': imb, 'da': da}


# ------------------------------------------------------------------ panels and the hourly construction
BOUNDARY_NS = np.array([pd.Timestamp(b).value for b, _ in cal.BOUNDARIES], dtype='int64')
END_NS = pd.Timestamp(cal.WINDOW_END).value
FI_SPLIT_NS = pd.Timestamp(cal.FI_PRICE_FORMULA).value
SEAM_NS = pd.Timestamp(cal.DAY_AHEAD_15M).value
CORR_END_NS = pd.Timestamp(cal.MANUAL_CORRECTIONS_END).value


def period_codes(index: pd.DatetimeIndex) -> np.ndarray:
    """0 R1, 1 transition, 2 R2, 3 R3 for every instant (vectorised `cal.regime_of`); refuses outside the window."""
    ns = index.asi8
    codes = np.searchsorted(BOUNDARY_NS, ns, side='right') - 1
    if (codes < 0).any() or (ns >= END_NS).any():
        raise ReconciliationError('R-3: an instant lies outside the window')
    return codes.astype('int64')


def zone_panel(imb: pd.DataFrame, da15: pd.DataFrame, zone: str) -> Dict[str, Any]:
    """One zone's 15-minute panel: imbalance price, the day-ahead price it's compared with, and eSett's
    own difference and implied day-ahead. FI's day-ahead is eSett's implied price (checked by R-7).
    """
    a = imb[imb['zone'] == zone]
    ts = pd.DatetimeIndex(a.index)
    if zone in IMAGE_ZONES:
        b = da15[da15['zone'] == zone]
        if len(b) != len(a) or not (pd.DatetimeIndex(b.index) == ts).all():
            raise ReconciliationError(f'R-1: {zone}: the day-ahead and imbalance indexes differ')
        da_v, da_source = b['value'].to_numpy(dtype=float), 'published day-ahead'
    else:
        da_v, da_source = a['da_implied_esett'].to_numpy(dtype=float), 'implied by the imbalance source'
    if len(ts) % 4 or ts[0].minute != 0 or not (ts[::4].minute == 0).all():
        raise ReconciliationError(f'R-4: {zone}: the 15-minute index does not tile whole UTC hours')
    return {'zone': zone, 'ts': ts, 'imb': a['value'].to_numpy(dtype=float), 'da': da_v, 'da_source': da_source,
            'spot_diff': a['spot_diff_esett'].to_numpy(dtype=float),
            'da_implied': a['da_implied_esett'].to_numpy(dtype=float),
            'main_dir': a['main_dir'].to_numpy(dtype=float)}


def hourly_gap(imb_v: np.ndarray, da_v: np.ndarray) -> np.ndarray:
    """g_h = mean imbalance price over the four periods of the UTC hour - mean day-ahead price over the
    same four periods. Arithmetic means, equal weights.
    """
    return imb_v.reshape(-1, 4).mean(axis=1) - da_v.reshape(-1, 4).mean(axis=1)


# ------------------------------------------------------------------ framework wrappers
def tail_index(x: np.ndarray, series: str, calls: List[dict]) -> Dict[str, Any]:
    """Student-t nu on the demeaned series (t.fit), then moment_validity at framework defaults. No stop
    when nu falls below a cliff, that's what E3 is there to show.
    """
    # limits: basic form, one global t fit (body drives nu, zero mass drags it down), iid refits. other methods easily address these
    from scipy import stats as sp_stats
    xd = np.asarray(x, dtype=float) - float(np.mean(x))
    df_point = float(sp_stats.t.fit(xd)[0])
    res = inference.moment_validity(xd, df_point)
    calls.append({'fn': 't.fit', 'params': {'library': 'scipy.stats'}, 'series': f'{series}_demeaned',
                  'returns': _clean(df_point)})
    calls.append({'fn': 'moment_validity', 'series': f'{series}_demeaned',
                  'params': {'df_point': repr(df_point), 'defaults': 'framework',
                             'n_boot': int(inference._MOMENT_VALIDITY_BOOT),
                             'subsample_cap': int(inference._MOMENT_VALIDITY_SUBSAMPLE),
                             'seed': int(inference._DIST_HOLDOUT_SEED)},
                  'returns': _clean(dict(res))})
    delicensed = list(res.get('delicensed') or [])
    ci = res.get('df_ci')
    lo, hi = (ci if ci is not None else (None, None))
    verdict = 'not assessed' if ci is None else ('delicensed' if 'bootstrap_mean_ci' in delicensed else 'licensed')
    lo, hi = _finite_or_none(lo), _finite_or_none(hi)
    return {'nu': _finite_or_none(df_point), 'lo': lo, 'hi': hi, 'mean_exists': res.get('mean_exists'),
            'variance_exists': res.get('variance_exists'), 'delicensed': delicensed,
            'licensed': list(res.get('licensed') or []), 'flags': list(res.get('flags') or []), 'note': res.get('note'),
            'verdict': verdict, 'below_2': None if hi is None else int(hi < 2.0),
            'below_4': None if hi is None else int(hi < 4.0), 'n': int(xd.size), 'demeaned': xd}


def mean_interval(x: np.ndarray, series: str, seed: int, calls: List[dict]) -> Tuple[Optional[float], Optional[float], float]:
    """Stationary-bootstrap percentile interval on a mean, block length from the series."""
    bl = float(trade.block_length_floored(x))
    calls.append({'fn': 'block_length_floored', 'params': {}, 'series': series, 'returns': _clean(bl)})
    lo, hi = inference.stationary_bootstrap_ci(x, stat_fn=None, reps=REPS, ci=CI_LEVEL, block_size=bl, seed=seed)
    calls.append({'fn': 'stationary_bootstrap_ci', 'series': series,
                  'params': {'stat_fn': 'mean', 'reps': REPS, 'ci': repr(CI_LEVEL), 'block_size': repr(bl), 'seed': seed},
                  'returns': _clean([lo, hi])})
    return _finite_or_none(lo), _finite_or_none(hi), bl


# ------------------------------------------------------------------ gates that need no statistic
def r1_residual(imb_v: np.ndarray, da_v: np.ndarray, spot: np.ndarray) -> np.ndarray:
    return (imb_v - da_v) - spot


def r1_cells(panels: Mapping[str, Mapping[str, Any]], *, da_override: Optional[Mapping[str, np.ndarray]] = None,
             sign: float = 1.0) -> Dict[str, Dict[str, Any]]:
    """Per Energinet zone: the share of periods where our period gap equals eSett's imblSpotDifferencePrice (R-1)."""
    out = {}
    for z in IMAGE_ZONES:
        p = panels[z]
        da_v = da_override[z] if da_override is not None else p['da']
        gap = sign * (p['imb'] - da_v)
        resid = gap - p['spot_diff']
        bad = np.flatnonzero(~(np.abs(resid) <= R1_TOL))            # fails closed on NaN
        out[z] = {'n_periods': int(resid.size), 'n_exceptions': int(bad.size),
                  'share_equal': float(1.0 - bad.size / resid.size), 'max_abs_resid': float(np.max(np.abs(resid))),
                  'exceptions': [{'ts': _iso(p['ts'][i]), 'resid': float(resid[i])} for i in bad[:200]]}
    return out


def gate_r1(panels) -> Dict[str, Any]:
    cells = r1_cells(panels)
    worst = min(c['share_equal'] for c in cells.values())
    return {'id': 'R-1', 'name': 'period_gap_vs_source_difference', 'observed': worst, 'target': SHARE_MIN,
            'tol': R1_TOL, 'zones': {z: {k: v for k, v in c.items() if k != 'exceptions'} for z, c in cells.items()},
            'n_periods': sum(c['n_periods'] for c in cells.values()),
            'passed': bool(all(c['share_equal'] >= SHARE_MIN for c in cells.values())),
            '_exceptions': {z: c['exceptions'] for z, c in cells.items()}}


def hourly_repeat_after_seam(p: Mapping[str, Any]) -> np.ndarray:
    """The planted defect of R-6: after 2025-10-01 the day-ahead is replaced by its hourly mean, repeated."""
    da = p['da'].copy()
    post = p['ts'].asi8 >= SEAM_NS
    block = da[post].reshape(-1, 4)
    da[post] = np.repeat(block.mean(axis=1), 4)
    return da


def gate_r6(panels) -> Dict[str, Any]:
    """R-6: the control of R-1. A sign flip and an hourly day-ahead repeated after the seam must each fail R-1."""
    flipped = r1_cells(panels, sign=-1.0)
    repeated = r1_cells(panels, da_override={z: hourly_repeat_after_seam(panels[z]) for z in IMAGE_ZONES})
    caught_flip = not all(c['share_equal'] >= SHARE_MIN for c in flipped.values())
    caught_repeat = not all(c['share_equal'] >= SHARE_MIN for c in repeated.values())
    return {'id': 'R-6', 'name': 'control_of_r1', 'observed': [caught_flip, caught_repeat], 'target': [True, True],
            'tol': 'exact', 'control_caught': bool(caught_flip and caught_repeat),
            'sign_flip_shares': {z: c['share_equal'] for z, c in flipped.items()},
            'hourly_repeat_shares': {z: c['share_equal'] for z, c in repeated.items()},
            'passed': bool(caught_flip and caught_repeat)}


def gate_r7(panels) -> Dict[str, Any]:
    """R-7: eSett's implied day-ahead equals the published one where both exist (backs FI's construction)."""
    zones, worst = {}, 1.0
    for z in IMAGE_ZONES:
        p = panels[z]
        d = np.abs(p['da_implied'] - p['da'])
        raw = np.abs((p['imb'] - p['spot_diff']) - p['da'])
        share = float(np.mean(d <= R1_TOL))
        zones[z] = {'share_equal': share, 'max_abs_diff': float(d.max()),
                    'share_equal_unrounded': float(np.mean(raw <= R1_TOL)), 'max_abs_diff_unrounded': float(raw.max())}
        worst = min(worst, share)
    return {'id': 'R-7', 'name': 'implied_day_ahead_vs_published', 'observed': worst, 'target': SHARE_MIN,
            'tol': R1_TOL, 'zones': zones, 'passed': bool(worst >= SHARE_MIN),
            'note': 'on the four zones R-7 restates R-1 up to the rounding of the implied price to 0.01, which uses '
                    'at most 0.005 of the 0.011 tolerance; the unrounded shares are recorded beside'}


R3_TABLE = (  # (constant, offset in seconds, function, expected), typed by hand
    ('WINDOW_START', -1, 'regime_of', 'C03'), ('WINDOW_START', 0, 'regime_of', 'R1'),
    ('EAM_GO_LIVE', -1, 'regime_of', 'R1'), ('EAM_GO_LIVE', 0, 'regime_of', 'transition'),
    ('IMBALANCE_PRICE_15M', -1, 'regime_of', 'transition'), ('IMBALANCE_PRICE_15M', 0, 'regime_of', 'R2'),
    ('DAY_AHEAD_15M', -1, 'in_r2b', False), ('DAY_AHEAD_15M', 0, 'in_r2b', True),
    ('DAY_AHEAD_15M', -1, 'regime_of', 'R2'), ('DAY_AHEAD_15M', 0, 'regime_of', 'R2'),
    ('MANUAL_CORRECTIONS_END', -1, 'regime_of', 'R2'), ('MANUAL_CORRECTIONS_END', 0, 'regime_of', 'R3'),
    ('MANUAL_CORRECTIONS_END', -1, 'in_r2b', True), ('MANUAL_CORRECTIONS_END', 0, 'in_r2b', False),
    ('FI_PRICE_FORMULA', -1, 'regime_fi', 'R3a'), ('FI_PRICE_FORMULA', 0, 'regime_fi', 'R3b'),
    ('WINDOW_END', -1, 'regime_of', 'R3'), ('WINDOW_END', 0, 'regime_of', 'C03'),
)


# UTC instants typed by hand from the primary sources: R-3 checks the calendar's constants against them,
# so a typo in the calendar can't move the boundaries and the probes together unnoticed
BRIEF_UTC = {'EAM_GO_LIVE': '2025-03-04T12:00:00Z', 'IMBALANCE_PRICE_15M': '2025-03-18T23:00:00Z',
             'DAY_AHEAD_15M': '2025-09-30T22:00:00Z', 'MANUAL_CORRECTIONS_END': '2025-12-07T23:00:00Z',
             'FI_PRICE_FORMULA': '2026-05-31T21:00:00Z', 'WINDOW_START': '2023-12-31T23:00:00Z',
             'WINDOW_END': '2026-09-30T22:00:00Z'}


def boundary_cases() -> List[Dict[str, Any]]:
    out = []
    for name, offset, fn, expected in R3_TABLE:
        t = cal.CONSTANTS[name][0] + timedelta(seconds=offset)
        try:
            got = getattr(cal, fn)(t)
        except cal.CalendarCoverageError as exc:
            got = str(exc)[:3]
        out.append({'constant': name, 'offset_s': offset, 'fn': fn, 'expected': expected, 'got': got,
                    'ok': got == expected})
    return out


def gate_r3(imb: pd.DataFrame, panels) -> Dict[str, Any]:
    cases = boundary_cases()
    constants = {k: (_iso(cal.CONSTANTS[k][0]), v) for k, v in BRIEF_UTC.items()}
    constants_ok = all(a == b for a, b in constants.values())
    instants = pd.DatetimeIndex(pd.unique(imb.index))
    scalar = np.array([PERIOD_LABELS.index(cal.regime_of(t.to_pydatetime())) for t in instants], dtype='int64')
    vector = period_codes(instants)
    rows_codes = period_codes(pd.DatetimeIndex(imb.index))              # every row of the derived file, vectorised
    rows_scalar = pd.Series(scalar, index=instants).reindex(pd.DatetimeIndex(imb.index)).to_numpy()
    rows_agree = bool(np.array_equal(rows_codes, rows_scalar))          # ... against the scalar function, row by row
    hours_ok = all(bool((period_codes(p['ts'])[::4].repeat(4) == period_codes(p['ts'])).all()) for p in panels.values())
    firsts = {}
    for z, p in panels.items():
        q = p['imb'].reshape(-1, 4)
        varied = np.flatnonzero((q != q[:, :1]).any(axis=1))
        first = p['ts'][varied[0] * 4] if varied.size else None
        firsts[z] = {'first_hour': _iso(first) if first is not None else None,
                     'local_day': cal.local_date(first.to_pydatetime(), z).isoformat() if first is not None else None}
    first_ok = all(f['local_day'] == cal.FIRST_WITHIN_HOUR_VARIATION_LOCAL.isoformat() for f in firsts.values())
    agree = bool((scalar == vector).all())
    passed = (all(c['ok'] for c in cases) and constants_ok and agree and rows_agree and hours_ok and first_ok)
    return {'id': 'R-3', 'name': 'regime_function', 'observed': sum(c['ok'] for c in cases), 'target': len(cases),
            'tol': 'exact', 'n_cases': len(cases), 'cases': cases, 'constants_vs_typed_table': constants,
            'constants_ok': constants_ok, 'n_instants': int(instants.size), 'n_rows': int(rows_codes.size),
            'scalar_equals_vector': agree, 'rows_equal_scalar': rows_agree, 'hour_equals_periods': hours_ok,
            'first_within_hour_variation': firsts, 'passed': bool(passed)}


def gate_r4(panels) -> Dict[str, Any]:
    want = {k: cal.EXPECTED_HOURS[k] for k in ('R1', 'transition', 'R2', 'R3')}
    observed, utc_bad = {}, {}
    for z, p in panels.items():
        hours = p['ts'][::4]
        codes = period_codes(hours)
        observed[z] = {PERIOD_LABELS[c]: int((codes == c).sum()) for c in range(4)}
        if z == 'FI':
            fi = hours.asi8
            observed[z]['R3a_FI'] = int(((fi >= CORR_END_NS) & (fi < FI_SPLIT_NS)).sum())
            observed[z]['R3b_FI'] = int((fi >= FI_SPLIT_NS).sum())
        per_day = pd.Series(1, index=p['ts']).groupby(p['ts'].strftime('%Y-%m-%d')).size()
        edge = {cal.WINDOW_START.strftime('%Y-%m-%d'): 4, (cal.WINDOW_END - cal.PERIOD).strftime('%Y-%m-%d'): 88}
        utc_bad[z] = [(d, int(n)) for d, n in per_day.items() if n != edge.get(d, 96)]
    ok = all({k: observed[z][k] for k in want} == want for z in panels) and not any(utc_bad.values())
    ok &= observed['FI']['R3a_FI'] == cal.EXPECTED_HOURS['R3a_FI'] and observed['FI']['R3b_FI'] == cal.EXPECTED_HOURS['R3b_FI']
    r2b = {z: int(((p['ts'].asi8 >= SEAM_NS) & (p['ts'].asi8 < CORR_END_NS)).sum()) for z, p in panels.items()}
    ok &= all(n == cal.EXPECTED_PERIODS['R2b'] for n in r2b.values())
    return {'id': 'R-4', 'name': 'hour_census', 'observed': observed, 'target': {**want, 'R3a_FI': cal.EXPECTED_HOURS['R3a_FI'],
                                                                                 'R3b_FI': cal.EXPECTED_HOURS['R3b_FI']},
            'tol': 'exact', 'r2b_periods': r2b, 'utc_day_mismatches': utc_bad,
            'edge_utc_days': {cal.WINDOW_START.strftime('%Y-%m-%d'): 4, (cal.WINDOW_END - cal.PERIOD).strftime('%Y-%m-%d'): 88},
            'passed': bool(ok)}


# ------------------------------------------------------------------ the statistics
def month_index(hours: pd.DatetimeIndex, zone: str) -> np.ndarray:
    keys = cal.month_keys()
    pos = {k: i for i, k in enumerate(keys)}
    months = hours.tz_convert(cal.TZ_NAME_OF_ZONE[zone]).strftime('%Y-%m')
    return np.array([pos.get(m, -1) for m in months], dtype='int64')


def zone_statistics(p: Mapping[str, Any], seed: int, calls: List[dict]) -> Dict[str, Any]:
    z = p['zone']
    hours = p['ts'][::4]
    g = hourly_gap(p['imb'], p['da'])
    codes = period_codes(hours)
    midx = month_index(hours, z)
    g15 = p['imb'] - p['da']
    codes15 = np.repeat(codes, 4)
    ns15 = p['ts'].asi8
    s: Dict[str, Any] = {'zone': z, 'hours': hours, 'gap_hourly': g, 'codes': codes, 'month_idx': midx, 'gap15': g15,
                         'main_dir': p['main_dir']}
    s['n_hours'] = {PERIOD_LABELS[c]: int((codes == c).sum()) for c in range(4)}
    s['n_hours_window'] = int(g.size)
    absg = np.abs(g)
    s['gap_abs'] = {PERIOD_LABELS[c]: float(absg[codes == c].mean()) for c in range(4)}
    s['gap_mean'] = {PERIOD_LABELS[c]: float(g[codes == c].mean()) for c in range(4)}
    s['gap_q95'] = {PERIOD_LABELS[c]: float(np.quantile(absg[codes == c], 0.95, method=QUANTILE_METHOD)) for c in range(4)}
    s['gap_abs_full'] = float(absg.mean())
    n_months = len(cal.month_keys())
    s['gap_abs_month'] = np.array([absg[midx == m].mean() for m in range(n_months)], dtype=float)
    s['n_hours_month'] = np.array([(midx == m).sum() for m in range(n_months)], dtype='int64')
    s['n_hours_dropped_month'] = int((midx < 0).sum())
    s['dir_share'] = {}
    for c in (0, 2, 3):
        md = p['main_dir'][codes15 == c]
        s['dir_share'][PERIOD_LABELS[c]] = {'up': float(np.mean(md == 1)), 'down': float(np.mean(md == -1)),
                                            'none': float(np.mean(md == 0))}
    r2b15 = (ns15 >= SEAM_NS) & (ns15 < CORR_END_NS)
    r3_15 = codes15 == 3
    s['gap15_abs'] = {'R2b': float(np.abs(g15[r2b15]).mean()), 'R3': float(np.abs(g15[r3_15]).mean())}
    s['gap15_over_hourly_r3'] = s['gap15_abs']['R3'] / s['gap_abs']['R3']
    s['regime_ratio'] = s['gap_abs']['R3'] / s['gap_abs']['R1']
    # the interval on the current regime's mean absolute gap, preceded by moment_validity on the same series
    r3_abs = absg[codes == 3]
    s['abs_r3_moment'] = tail_index(r3_abs, f'gap_abs_h_{z.lower()}_r3', calls)
    s['gap_abs_r3_ci'] = mean_interval(r3_abs, f'gap_abs_h_{z.lower()}_r3', seed, calls)
    # E3: the tail index of the demeaned hourly gap, per regime (FI also R3a / R3b), and the 15-minute R3 sensitivity
    s['tails'] = {}
    for c, name in ((0, 'R1'), (2, 'R2'), (3, 'R3')):
        s['tails'][name] = tail_index(g[codes == c], f'gap_h_{z.lower()}_{name.lower()}', calls)
    if z == 'FI':
        hns = hours.asi8
        r3a = (codes == 3) & (hns < FI_SPLIT_NS)
        r3b = (codes == 3) & (hns >= FI_SPLIT_NS)
        s['gap_abs']['R3a'] = float(absg[r3a].mean())
        s['gap_abs']['R3b'] = float(absg[r3b].mean())
        s['n_hours']['R3a'] = int(r3a.sum())
        s['n_hours']['R3b'] = int(r3b.sum())
        s['tails']['R3a'] = tail_index(g[r3a], 'gap_h_fi_r3a', calls)
        s['tails']['R3b'] = tail_index(g[r3b], 'gap_h_fi_r3b', calls)
    s['tails15_r3'] = tail_index(g15[r3_15], f'gap_15m_{z.lower()}_r3', calls)
    s['e2'] = e2_statistics(p, calls)
    return s


def e2_statistics(p: Mapping[str, Any], calls: List[dict]) -> Dict[str, Any]:
    """From 1 Oct 2025: the day-ahead price's shape inside the hour, and the quarter where the 15-minute
    gap peaks. Hours whose largest |g_t| is tied across quarters are left out of the share.
    """
    z = p['zone']
    post = p['ts'].asi8 >= SEAM_NS
    ts = p['ts'][post]
    da = p['da'][post].reshape(-1, 4)
    dev = da - da.mean(axis=1, keepdims=True)
    local_hour = ts[::4].tz_convert(cal.TZ_NAME_OF_ZONE[z]).hour.to_numpy()
    qshape = np.array([dev[local_hour == h].mean(axis=0) for h in range(24)], dtype=float)
    flat = int(np.argmax(np.abs(qshape)))
    peak_h, peak_q = divmod(flat, 4)
    g = (p['imb'][post] - p['da'][post]).reshape(-1, 4)
    absg = np.abs(g)
    is_max = absg == absg.max(axis=1, keepdims=True)
    unique = is_max.sum(axis=1) == 1
    which = np.argmax(is_max[unique], axis=1)
    counts = np.array([(which == q).sum() for q in range(4)], dtype='int64')
    n = int(unique.sum())
    shares = counts / n if n else np.full(4, np.nan)
    rank1 = int(np.argmax(counts))
    quarter_ci = []
    for q in range(4):                                       # every quarter's share with its Wilson interval
        qlo, qhi = inference.wilson_interval(int(counts[q]), n)
        calls.append({'fn': 'wilson_interval', 'series': f'gap15_peak_quarter_{z.lower()}_q{q + 1}',
                      'params': {'k': int(counts[q]), 'n': n, 'alpha': 0.05}, 'returns': _clean([qlo, qhi])})
        quarter_ci.append((_finite_or_none(qlo), _finite_or_none(qhi)))
    lo, hi = quarter_ci[rank1]
    excludes = lo is not None and hi is not None and (lo > 0.25 or hi < 0.25)
    return {'qshape': qshape, 'qshape_abs_peak': float(abs(qshape[peak_h, peak_q])),
            'qshape_peak_signed': float(qshape[peak_h, peak_q]), 'peak_hour': int(peak_h), 'peak_quarter': int(peak_q + 1),
            'peak_counts': counts, 'peak_n': n, 'peak_ties': int((~unique).sum()), 'peak_shares': shares,
            'quarter_ci': quarter_ci,
            'rank1_quarter': rank1 + 1, 'rank1_ci': (lo, hi), 'rank1_excludes_quarter': bool(excludes),
            'n_hours_post': int(g.shape[0])}


def gate_r2(stats: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """R-2: R2 and R3 means against the first exploratory run; soft above 2.0, stop above 5.0 (R1 only
    reported).
    """
    rows, soft, worst = [], [], 0.0
    for z in ZONES:
        for i, r in enumerate(('R1', 'R2', 'R3')):
            obs = stats[z]['gap_abs'][r]
            dev = obs - BALLPARK[z][i]
            row = {'zone': z, 'regime': r, 'ballpark': BALLPARK[z][i], 'observed': obs, 'dev': dev, 'gated': r != 'R1'}
            rows.append(row)
            if r != 'R1':
                worst = max(worst, abs(dev)) if np.isfinite(dev) else float('inf')   # fails closed on NaN
                if not abs(dev) <= R2_SOFT:
                    soft.append(row)
    trans = [{'zone': z, 'ballpark': v, 'observed': stats[z]['gap_abs']['transition'],
              'dev': stats[z]['gap_abs']['transition'] - v} for z, v in BALLPARK_TRANSITION.items()]
    return {'id': 'R-2', 'name': 'ballpark_section_12', 'observed': worst, 'target': R2_STOP, 'tol': R2_SOFT,
            'soft_tol': R2_SOFT, 'hard_tol': R2_STOP, 'rows': rows, 'soft_deviations': soft, 'transition': trans,
            'passed': bool(worst <= R2_STOP)}


def compute(inputs: Mapping[str, Any], *, seed: int) -> Dict[str, Any]:
    imb, da = inputs['imb'], inputs['da']
    da15 = energinet_da.expand_to_15m(da)
    panels = {z: zone_panel(imb, da15, z) for z in ZONES}
    gates = [gate_r1(panels), gate_r3(imb, panels), gate_r4(panels), gate_r6(panels), gate_r7(panels)]
    failed = [g for g in gates if not g['passed']]
    if failed:
        raise ReconciliationError('a gate failed before any statistic:\n  ' + '\n  '.join(
            f'{g["id"]} {g["name"]}: observed {g["observed"]!r}, target {g["target"]!r}' for g in failed))
    calls: List[dict] = []
    stats = {}
    for z in ZONES:
        t0 = time.perf_counter()
        stats[z] = zone_statistics(panels[z], seed, calls)
        print(f'  {z}: statistics in {time.perf_counter() - t0:.1f} s')
    r2 = gate_r2(stats)
    if not r2['passed']:
        raise ReconciliationError(f'R-2: a regime mean sits {r2["observed"]:.2f} EUR/MWh from the exploratory ballpark, '
                                  f'above the stop at {R2_STOP}: {r2["soft_deviations"]}')
    gates.insert(1, r2)
    licensed_zones = [z for z in IMAGE_ZONES if stats[z]['e2']['qshape_abs_peak'] >= E2_PEAK_MIN
                      and stats[z]['e2']['rank1_excludes_quarter']]
    return {'panels': panels, 'stats': stats, 'gates': gates, 'calls': calls,
            'e2_licensed': len(licensed_zones) >= E2_ZONES_MIN, 'e2_licensed_zones': licensed_zones}


# ------------------------------------------------------------------ the pack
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


def _pins(files: Sequence[Path]) -> Dict[str, str]:
    return {drv.repo_rel(f): canon.sha256_file(f) for f in files}


def build_arrays(computed: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for z, s in computed['stats'].items():
        zl = z.lower()
        out[f'gap_hourly_{zl}'] = s['gap_hourly']
        out[f'period_code_{zl}'] = s['codes'].astype(float)
        out[f'month_idx_{zl}'] = s['month_idx'].astype(float)
        out[f'gap_abs_month_{zl}'] = s['gap_abs_month']
        out[f'n_hours_month_{zl}'] = s['n_hours_month'].astype(float)
        out[f'gap15_{zl}'] = s['gap15']
        out[f'main_dir_{zl}'] = s['main_dir']
        out[f'qshape_{zl}'] = s['e2']['qshape']
        out[f'gap15_peak_counts_{zl}'] = s['e2']['peak_counts'].astype(float)
        for r, t in s['tails'].items():
            out[f'gap_demeaned_{zl}_{r.lower()}'] = t['demeaned']
    return out


def build_pack(inputs: Mapping[str, Any], computed: Mapping[str, Any], *, seed: int, script_path: Path
               ) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    stats = computed['stats']
    pack = xp.new_pack(POST_ID)
    nb = _Numbers(pack)
    params: Dict[str, Any] = {}
    zone_table: Dict[str, Any] = {}
    nb.add('n_months', len(cal.month_keys()), 'descriptive', 'int')
    for z in ZONES:
        s, zl = stats[z], z.lower()
        regimes = list(REGIMES) + (['R3a', 'R3b'] if z == 'FI' else [])
        for r in regimes:
            rl = r.lower()
            nb.add(f'n_hours_{zl}_{rl}', s['n_hours'][r], 'descriptive', 'int')
            nb.add(f'gap_abs_regime_{zl}_{rl}', s['gap_abs'][r], 'descriptive', 'f1')
            nb.add(f'gap_abs_regime_{zl}_{rl}_f0', s['gap_abs'][r], 'descriptive', 'f0')
        for r in REGIMES:
            rl = r.lower()
            nb.add(f'gap_mean_regime_{zl}_{rl}', s['gap_mean'][r], 'descriptive', 'f1')
            nb.add(f'gap_q95_regime_{zl}_{rl}', s['gap_q95'][r], 'descriptive', 'f1')
            for d in ('up', 'down', 'none'):
                nb.add(f'dir_share_{zl}_{rl}_{d}', s['dir_share'][r][d], 'descriptive', 'pct1')
        nb.add(f'n_hours_transition_{zl}', s['n_hours']['transition'], 'descriptive', 'int')
        nb.add(f'n_hours_window_{zl}', s['n_hours_window'], 'descriptive', 'int')
        nb.add(f'n_hours_dropped_month_{zl}', s['n_hours_dropped_month'], 'descriptive', 'int')
        nb.add(f'gap_abs_transition_{zl}', s['gap_abs']['transition'], 'descriptive', 'f1')
        nb.add(f'gap_abs_full_{zl}', s['gap_abs_full'], 'descriptive', 'f1')
        nb.add(f'gap_abs_full_{zl}_f0', s['gap_abs_full'], 'descriptive', 'f0')
        nb.add(f'gap15_abs_regime_{zl}_r2b', s['gap15_abs']['R2b'], 'descriptive', 'f1')
        nb.add(f'gap15_abs_regime_{zl}_r3', s['gap15_abs']['R3'], 'descriptive', 'f1')
        nb.add(f'gap15_over_hourly_{zl}_r3', s['gap15_over_hourly_r3'], 'descriptive', 'f2')
        nb.add(f'regime_ratio_{zl}', s['regime_ratio'], 'descriptive', 'f1')
        lo, hi, bl = s['gap_abs_r3_ci']
        nb.add(f'gap_abs_r3_ci_lo_{zl}', lo, 'test', 'f1')
        nb.add(f'gap_abs_r3_ci_hi_{zl}', hi, 'test', 'f1')
        params[f'block_length_r3_{zl}'] = repr(bl)
        m = s['abs_r3_moment']
        nb.add(f'nu_abs_{zl}_r3', m['nu'], 'descriptive', 'f1')
        nb.add(f'nu_abs_ci_lo_{zl}_r3', m['lo'], 'test', 'f1')
        nb.add(f'nu_abs_ci_hi_{zl}_r3', m['hi'], 'test', 'f1')
        params[f'ci_moment_verdict_{zl}'] = m['verdict']
        zt: Dict[str, Any] = {}
        for r, t in s['tails'].items():
            rl = r.lower()
            nb.add(f'nu_{zl}_{rl}', t['nu'], 'descriptive', 'f1')
            nb.add(f'nu_ci_lo_{zl}_{rl}', t['lo'], 'test', 'f1')
            nb.add(f'nu_ci_hi_{zl}_{rl}', t['hi'], 'test', 'f1')
            nb.add(f'below_2_{zl}_{rl}', t['below_2'], 'test', 'int')
            nb.add(f'below_4_{zl}_{rl}', t['below_4'], 'test', 'int')
            for k in ('mean_exists', 'variance_exists', 'verdict'):
                params[f'{k}_{zl}_{rl}'] = str(t[k])
            params[f'delicensed_{zl}_{rl}'] = ','.join(t['delicensed'])
            zt[r] = {k: t[k] for k in ('nu', 'lo', 'hi', 'mean_exists', 'variance_exists', 'delicensed', 'licensed',
                                       'flags', 'note', 'verdict', 'below_2', 'below_4', 'n')}
        t = s['tails15_r3']
        nb.add(f'nu15_{zl}_r3', t['nu'], 'descriptive', 'f1')
        nb.add(f'nu15_ci_lo_{zl}_r3', t['lo'], 'test', 'f1')
        nb.add(f'nu15_ci_hi_{zl}_r3', t['hi'], 'test', 'f1')
        nb.add(f'below15_2_{zl}_r3', t['below_2'], 'test', 'int')
        nb.add(f'below15_4_{zl}_r3', t['below_4'], 'test', 'int')
        for k in ('mean_exists', 'variance_exists', 'verdict'):
            params[f'{k}15_{zl}_r3'] = str(t[k])
        params[f'delicensed15_{zl}_r3'] = ','.join(t['delicensed'])
        zt['R3_15min'] = {k: t[k] for k in ('nu', 'lo', 'hi', 'mean_exists', 'variance_exists', 'delicensed', 'licensed',
                                            'flags', 'note', 'verdict', 'below_2', 'below_4', 'n')}
        zt['abs_R3_ci_guard'] = {k: m[k] for k in ('nu', 'lo', 'hi', 'mean_exists', 'variance_exists', 'delicensed',
                                                   'verdict', 'n')}
        e = s['e2']
        nb.add(f'qshape_abs_peak_{zl}', e['qshape_abs_peak'], 'descriptive', 'f1')
        params[f'qshape_peak_hour_{zl}'] = e['peak_hour']
        params[f'qshape_peak_quarter_{zl}'] = e['peak_quarter']
        for q in range(4):
            nb.add(f'gap15_peak_share_{zl}_q{q + 1}', float(e['peak_shares'][q]), 'descriptive', 'pct1')
            nb.add(f'gap15_peak_share_ci_lo_{zl}_q{q + 1}', e['quarter_ci'][q][0], 'test', 'pct1')
            nb.add(f'gap15_peak_share_ci_hi_{zl}_q{q + 1}', e['quarter_ci'][q][1], 'test', 'pct1')
        nb.add(f'gap15_peak_n_{zl}', e['peak_n'], 'descriptive', 'int')
        nb.add(f'gap15_peak_ties_{zl}', e['peak_ties'], 'descriptive', 'int')
        nb.add(f'gap15_peak_share_ci_lo_{zl}', e['rank1_ci'][0], 'test', 'pct1')
        nb.add(f'gap15_peak_share_ci_hi_{zl}', e['rank1_ci'][1], 'test', 'pct1')
        params[f'gap15_peak_rank1_quarter_{zl}'] = e['rank1_quarter']
        params[f'gap15_peak_rank1_excludes_quarter_{zl}'] = 'yes' if e['rank1_excludes_quarter'] else 'no'
        params[f'da_source_{zl}'] = computed['panels'][z]['da_source']
        zt['e2'] = {k: e[k] for k in ('qshape_abs_peak', 'qshape_peak_signed', 'peak_hour', 'peak_quarter', 'peak_n',
                                      'peak_ties', 'rank1_quarter', 'rank1_ci', 'rank1_excludes_quarter', 'n_hours_post')}
        zt['nu15_heavier_than_hourly_r3'] = (None if t['nu'] is None or s['tails']['R3']['nu'] is None
                                             else bool(t['nu'] < s['tails']['R3']['nu']))
        zone_table[z] = zt

    labels = cal.date_labels()
    params.update({'first_day_label': cal.day_label(cal.FIRST_DAY), 'last_day_label': cal.day_label(cal.LAST_DAY),
                   'date_eam_go_live': labels['EAM_GO_LIVE'], 'date_imbalance_15m': labels['IMBALANCE_PRICE_15M'],
                   'date_day_ahead_15m': labels['DAY_AHEAD_15M'], 'date_corrections_end': labels['MANUAL_CORRECTIONS_END'],
                   'zone_1': 'SE3', 'zone_2': 'SE4', 'zone_3': 'DK1', 'zone_4': 'NO2', 'zone_5': 'FI',
                   'cliff_mean': 1, 'cliff_variance': 2, 'cliff_sample_variance': 4, 'period_minutes': 15,
                   'aggregation': 'hourly_mean', 'quantile_method': QUANTILE_METHOD,
                   'peak_tie_rule': 'an hour whose largest absolute 15-minute gap is tied across quarters is excluded',
                   'e2_licensed': 'yes' if computed['e2_licensed'] else 'no',
                   'e2_licensed_zones': ','.join(computed['e2_licensed_zones']),
                   'regime_label_r1': 'before the activation market', 'regime_label_r2': '15-minute price, manual corrections',
                   'regime_label_r3': 'current rules', 'ghost_label': 'one backtest, one number',
                   'zone_order': ','.join(ZONES), 'image_zones': ','.join(IMAGE_ZONES), 'regime_order': ','.join(REGIMES),
                   'hero_zones': ','.join(HERO_ZONES),
                   'month_keys': ','.join(cal.month_keys())})

    # cautions: the two shown on the images, the data end always, the moment caution if the guard de-licenses, abstains
    xp.add_caution(pack, 'e1_resolution', CAUTIONS['e1_resolution'])
    xp.add_caution(pack, 'e3_tails', CAUTIONS['e3_tails'])
    xp.add_caution(pack, 'stale_data', CAUTIONS['stale_data'])
    delic = [z for z in ZONES if 'bootstrap_mean_ci' in stats[z]['abs_r3_moment']['delicensed']]
    if delic:
        xp.add_caution(pack, 'moment_delicensed', CAUTIONS['moment_delicensed'])
        params['covers_moment_delicensed'] = ','.join(f'gap_abs_r3_ci_{e}_{z.lower()}' for z in delic for e in ('lo', 'hi'))
    abstained: Dict[str, str] = {}
    for key in nb.withheld:
        stat = _abstain_stat(key)
        abstained.setdefault(stat, ABSTAIN_LABELS[stat])
    for stat, label in abstained.items():
        xp.add_caution(pack, f'abstain_{stat}', f'{label}: the primitive returned no value, so the number is withheld.')
    for c in pack['cautions']:
        voice_lint.assert_voice(c['text'], names=FORBIDDEN_NAMES, where=f'caution {c["key"]}')

    imb_m, da_m = inputs['imb_manifest'], inputs['da_manifest']
    snaps = inputs['snapshots']['esett'] + inputs['snapshots']['energinet']
    years = sorted({s['name'].split('__')[2][:4] for s in inputs['snapshots']['esett']})
    pack['data'] = {
        'dataset_id': 'nordic_imbalance_vs_dayahead', 'adapter': 'esett_sbp',
        'adapters': ['esett_sbp', 'energinet_da'],
        'source_files': [{'path': paths.lane_relative(inputs['imb_path']), 'sha256': imb_m['sha256'],
                          'role': 'imbalance prices at 15 minutes, five zones', 'adapter': 'esett_sbp',
                          'derived_utc': imb_m['derived_utc']},
                         {'path': paths.lane_relative(inputs['da_path']), 'sha256': da_m['sha256'],
                          'role': 'day-ahead prices, four areas; the gap and gates R-1, R-6, R-7', 'adapter': 'energinet_da',
                          'derived_utc': da_m['derived_utc']}],
        'window': list(imb_m['window']), 'window_utc': list(imb_m['window_utc']), 'last_delivery_day': imb_m['last_day'],
        'derived_utc': max(imb_m['derived_utc'], da_m['derived_utc']),
        'raw_store': {'path': 'applications/data_raw',
                      'months': [cal.WINDOW_START.strftime('%Y-%m')] + cal.month_keys(),   # 2023-12 holds the first hour
                      'n_files': len(snaps), 'fetch_ran': bool(imb_m['fetch_ran'] and da_m['fetch_ran']),
                      'stores': ['applications/data_raw/esett', 'applications/data_raw/energinet'],
                      'esett_years': years,
                      'snapshots': [{'path': s['path'], 'sha256': s['sha256'], 'manifest_sha256': s['manifest_sha256'],
                                     'rows': s['rows']} for s in snaps]},
        'granularity': 'PT15M', 'units': esett_sbp.UNITS, 'series': list(ZONES),
        'rows_used': int(imb_m['rows'] + da_m['rows']),
        'structural_notes': [
            'the gap is the imbalance price minus the day-ahead price, in EUR/MWh, per settlement period',
            'hourly averages over the four periods of the UTC hour give one resolution before and after 2025-03-19, '
            'when the imbalance price moved from hourly to 15 minutes',
            'the day-ahead price is hourly to 2025-09-30T21:00Z and at 15 minutes from 2025-09-30T22:00Z; an hourly '
            'price repeats across its four periods',
            'FI\'s day-ahead price is the one implied by the imbalance source (imbalance price minus its spot '
            'difference, rounded to 0.01); R-7 licenses the construction on the four zones where both exist',
            'regimes are half-open on the rules\' UTC instants; the transition 4 to 18 Mar 2025 is reported and '
            'excluded from the regime statistics',
            'local months and days in Europe/Stockholm for SE3, SE4, DK1 and NO2 and in Europe/Helsinki for FI; FI\'s '
            'hour starting 2026-09-30T21:00Z falls on local 1 Oct 2026 and is outside the 33 monthly means',
            'negative prices are legal and present; no zero floor',
            'prices from 19 Mar to 7 Dec 2025 carry the TSOs\' manual corrections; the data end 30 Sep 2026 by choice'],
        'validation': dict(inputs['validation']), 'validation_dayahead': dict(inputs['validation_dayahead']),
        'brief': {'path': paths.lane_relative(inputs['brief_path']), 'sha256': inputs['brief_sha']}}
    pack['params'] = params
    import scipy
    import arch
    lane_files = ('common/paths.py', 'common/calendar_nordic.py', 'common/derive_clean_nordic.py',
                  'common/fetch_nordic.py', 'common/adapters/__init__.py', 'common/adapters/esett_sbp.py',
                  'common/adapters/energinet_da.py')
    kit_files = [paths.KIT_DIR / f for f in ('exhibit_pack.py', 'lane.py', 'theme.py', 'voice_lint.py', 'ledger.py')]
    pack['code'] = {'exhibit_script_sha256': canon.sha256_file(script_path),
                    'framework_modules': paths.framework_pins(FRAMEWORK),
                    'acquisition_modules': paths.acquisition_pins(),
                    'acquisition_modules_nordic': drv.nordic_acquisition_pins(),
                    'kit_modules': _pins(kit_files),
                    'lane_modules': {f: canon.sha256_file(LANE_ROOT / f) for f in lane_files},
                    'libraries': {'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__,
                                  'arch': arch.__version__, 'python': sys.version.split()[0]},
                    'fonts': inputs['fonts'].pack_record(), 'theme': {'ground': 'dark', 'thread': 'energy'},
                    'seed': int(seed)}
    pack['calls'] = [_clean(c) for c in computed['calls']]
    pack['zone_table'] = _clean(zone_table)
    pack['axes'] = {'months': {'ticks': list(range(len(cal.month_keys()))),
                               'labels': [cal.month_label(k) for k in cal.month_keys()]},
                    'cliffs': xp.axis_block(list(CLIFFS), 'f0')}
    gates = [{k: v for k, v in g.items() if not k.startswith('_')} for g in computed['gates']]
    r1 = next(g for g in computed['gates'] if g['id'] == 'R-1')
    coherence = []                                   # the regime ratio against the displayed means
    for z in ZONES:
        zl = z.lower()
        shown = pack['numbers'][f'gap_abs_regime_{zl}_r3'] / pack['numbers'][f'gap_abs_regime_{zl}_r1']
        coherence.append({'key': f'regime_ratio_{zl}', 'displayed': pack['numbers'][f'regime_ratio_{zl}'],
                          'from_displayed_means': xp.round_for_display(shown, 'f1'),
                          'agree': xp.round_for_display(shown, 'f1') == pack['numbers'][f'regime_ratio_{zl}']})
    pack['reconciliation'] = {
        'gates': [_clean(g) for g in gates],
        'r1_exceptions': _clean(r1['_exceptions']),
        'display_coherence': _clean(coherence),
        'notes': ['R-2 compares with the exploratory-run ballpark, typed as constants; no earlier file is read.',
                  'R-5 recomputes every number from the saved arrays except the interval ends and the flags read off '
                  'them, which are reproduced through calls (moment_validity at its own seed, the stationary bootstrap '
                  'at code.seed, the Wilson interval in closed form).',
                  'The tail-index intervals come from moment_validity at framework defaults (its own seed); '
                  'code.seed governs the stationary bootstrap only.',
                  'Verdicts and flags compare unrounded values: an interval end displayed at a cliff (2.0, 4.0) can sit '
                  'on either side of it, and the flag beside it says which.',
                  'Number keys follow one scheme, <stat>_<zone>_<regime>: the tail index point is nu_<zone>_<regime>, '
                  'nu15_* keep their name, gap15_peak_quarter_share is gap15_peak_share_<zone>_q<n>.']}
    arrays = build_arrays(computed)
    return pack, arrays


# ------------------------------------------------------------------ R-5 and the write
R5_EXCLUDED_REASON = ('the interval ends of moment_validity (its own seeded bootstrap), of the stationary bootstrap '
                      '(code.seed) and of the Wilson interval, and the below-cliff flags read off those intervals: '
                      'reproduced through calls, not from the arrays')


def r5_excluded(key: str) -> bool:
    """Numbers R-5 doesn't recompute: interval ends and the flags derived from them."""
    return '_ci_' in key or key.startswith(('below_', 'below15_'))


def gate_r5(pack: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """R-5: every number that isn't an interval end reproduces from the saved arrays (as they'll be
    read back).

    Every key of numbers is either recomputed here or excluded by r5_excluded; a key in neither set
    fails the gate. A withheld number (None) must recompute to a non-finite value.
    """
    from scipy import stats as sp_stats
    raw = {k: pack['numbers_raw'].get(k, pack['numbers'][k]) for k in pack['numbers']}
    disp = pack['display']
    checks: Dict[str, Tuple[Optional[float], float]] = {}

    def add(key, value, shown=False):
        """Compare with the raw value; `shown=True` compares the displayed value (an *_f0 twin or an int)."""
        target = pack['numbers'][key] if shown else raw[key]
        checks[key] = (None if target is None else float(target), float(xp.round_for_display(float(value), disp[key])
                                                                         if shown else value))

    seam_pos = int((cal.DAY_AHEAD_15M - cal.WINDOW_START) / cal.PERIOD)
    corr_pos = int((cal.MANUAL_CORRECTIONS_END - cal.WINDOW_START) / cal.PERIOD)
    fi_pos = int((cal.FI_PRICE_FORMULA - cal.WINDOW_START) / timedelta(hours=1))
    add('n_months', len(cal.month_keys()), shown=True)
    for z in ZONES:
        zl = z.lower()
        g = arrays[f'gap_hourly_{zl}']
        codes = arrays[f'period_code_{zl}'].astype('int64')
        midx = arrays[f'month_idx_{zl}'].astype('int64')
        absg = np.abs(g)
        masks = {'r1': codes == 0, 'r2': codes == 2, 'r3': codes == 3}
        if z == 'FI':
            pos = np.arange(g.size)
            masks.update(r3a=(codes == 3) & (pos < fi_pos), r3b=(codes == 3) & (pos >= fi_pos))
        for r, m in masks.items():
            add(f'n_hours_{zl}_{r}', m.sum(), shown=True)
            add(f'gap_abs_regime_{zl}_{r}', absg[m].mean())
            add(f'gap_abs_regime_{zl}_{r}_f0', absg[m].mean(), shown=True)
            dm = arrays[f'gap_demeaned_{zl}_{r}']
            if not np.array_equal(dm, g[m] - g[m].mean()):
                checks[f'gap_demeaned_{zl}_{r}'] = (0.0, 1.0)
            add(f'nu_{zl}_{r}', sp_stats.t.fit(dm)[0])
        for c, r in ((0, 'r1'), (2, 'r2'), (3, 'r3')):
            add(f'gap_mean_regime_{zl}_{r}', g[codes == c].mean())
            add(f'gap_q95_regime_{zl}_{r}', np.quantile(absg[codes == c], 0.95, method=QUANTILE_METHOD))
            md = arrays[f'main_dir_{zl}'][np.repeat(codes, 4) == c]
            add(f'dir_share_{zl}_{r}_up', np.mean(md == 1))
            add(f'dir_share_{zl}_{r}_down', np.mean(md == -1))
            add(f'dir_share_{zl}_{r}_none', np.mean(md == 0))
        add(f'n_hours_transition_{zl}', (codes == 1).sum(), shown=True)
        add(f'n_hours_window_{zl}', g.size, shown=True)
        add(f'n_hours_dropped_month_{zl}', (midx < 0).sum(), shown=True)
        add(f'gap_abs_transition_{zl}', absg[codes == 1].mean())
        add(f'gap_abs_full_{zl}', absg.mean())
        add(f'gap_abs_full_{zl}_f0', absg.mean(), shown=True)
        add(f'regime_ratio_{zl}', absg[codes == 3].mean() / absg[codes == 0].mean())
        r3_abs = absg[codes == 3]
        add(f'nu_abs_{zl}_r3', sp_stats.t.fit(r3_abs - r3_abs.mean())[0])
        month = np.array([absg[midx == m].mean() for m in range(len(cal.month_keys()))])
        if not np.allclose(month, arrays[f'gap_abs_month_{zl}'], rtol=0, atol=R5_TOL):
            checks[f'gap_abs_month_{zl}'] = (0.0, float(np.max(np.abs(month - arrays[f'gap_abs_month_{zl}']))))
        if not np.array_equal(arrays[f'n_hours_month_{zl}'], np.array([(midx == m).sum() for m in range(len(month))])):
            checks[f'n_hours_month_{zl}'] = (0.0, 1.0)
        g15 = arrays[f'gap15_{zl}']
        r3_15 = g15[corr_pos:]
        add(f'gap15_abs_regime_{zl}_r2b', np.abs(g15[seam_pos:corr_pos]).mean())
        add(f'gap15_abs_regime_{zl}_r3', np.abs(r3_15).mean())
        add(f'gap15_over_hourly_{zl}_r3', np.abs(r3_15).mean() / r3_abs.mean())
        add(f'nu15_{zl}_r3', sp_stats.t.fit(r3_15 - r3_15.mean())[0])
        add(f'qshape_abs_peak_{zl}', np.max(np.abs(arrays[f'qshape_{zl}'])))
        post = np.abs(g15[seam_pos:].reshape(-1, 4))                 # the E2 counts, rebuilt from the gap itself
        is_max = post == post.max(axis=1, keepdims=True)
        unique = is_max.sum(axis=1) == 1
        counts = np.array([(np.argmax(is_max[unique], axis=1) == q).sum() for q in range(4)])
        if not np.array_equal(counts, arrays[f'gap15_peak_counts_{zl}']):
            checks[f'gap15_peak_counts_{zl}'] = (0.0, 1.0)
        add(f'gap15_peak_n_{zl}', unique.sum(), shown=True)
        add(f'gap15_peak_ties_{zl}', (~unique).sum(), shown=True)
        for i in range(4):
            add(f'gap15_peak_share_{zl}_q{i + 1}', counts[i] / counts.sum())
    failed, withheld, worst = [], [], 0.0
    for key, (target, value) in checks.items():
        if target is None:
            withheld.append(key)
            if np.isfinite(value):
                failed.append(key)                                   # withheld in the pack, finite from the arrays
            continue
        if not np.isfinite(value):
            failed.append(key)
            continue
        d = abs(target - value)
        worst = max(worst, d)
        if not d <= R5_TOL:                                          # fails closed on NaN
            failed.append(key)
    excluded = sorted(k for k in pack['numbers'] if r5_excluded(k))
    unaccounted = sorted(set(pack['numbers']) - set(checks) - set(excluded))
    return {'id': 'R-5', 'name': 'numbers_from_arrays', 'observed': worst, 'target': 0.0, 'tol': R5_TOL,
            'n_checked': len(checks), 'failed_keys': sorted(failed), 'withheld_keys': sorted(withheld),
            'excluded_keys': excluded, 'excluded_reason': R5_EXCLUDED_REASON, 'unaccounted_keys': unaccounted,
            'passed': bool(not failed and not unaccounted)}


def write_outputs(pack: Dict[str, Any], arrays: Mapping[str, np.ndarray], out_path) -> Tuple[str, Dict[str, Any]]:
    """R-5 first, in memory, on the arrays as they will be read back; then the arrays, their pins, the pack."""
    target = paths.require_in_lane(out_path)
    array_dir = target.parent / 'arrays'
    blobs: Dict[str, bytes] = {}
    pins: Dict[str, Any] = {}
    readback: Dict[str, np.ndarray] = {}
    for name, values in arrays.items():
        data = np.ascontiguousarray(values, dtype=np.float64)
        buffer = io.BytesIO()
        np.save(buffer, data, allow_pickle=False)
        blobs[name] = buffer.getvalue()
        readback[name] = np.load(io.BytesIO(blobs[name]), allow_pickle=False)
        pins[name] = {'path': f'arrays/{name}.npy', 'sha256': hashlib.sha256(blobs[name]).hexdigest(),
                      'shape': list(data.shape), 'dtype': 'float64'}
    r5 = gate_r5(pack, readback)
    if not r5['passed']:
        raise ReconciliationError(f'R-5: numbers do not reproduce from the arrays: {r5["failed_keys"][:10]} '
                                  f'(max diff {r5["observed"]!r})')
    pack['reconciliation']['gates'].insert(4, _clean(r5))
    ids = [g['id'] for g in pack['reconciliation']['gates']]
    if tuple(ids) != REQUIRED_GATES:
        raise ReconciliationError(f'R: the gate list {ids} is not {list(REQUIRED_GATES)}')
    pack['arrays'] = pins
    xp.assert_valid(pack, cautions_declared=CAUTIONS)
    array_dir.mkdir(parents=True, exist_ok=True)
    for name, blob in blobs.items():
        path = array_dir / f'{name}.npy'
        path.write_bytes(blob)
        if canon.sha256_file(path) != pins[name]['sha256']:
            raise ReconciliationError(f'R-5: {path.name} does not hash on disk to its in-memory pin')
    stray = sorted(p.name for p in array_dir.glob('*.npy') if p.stem not in pins)
    if stray:
        print(f'note: arrays/ holds files this pack does not pin (earlier runs; never read): {stray}')
    digest = xp.write_pack(target, pack, cautions_declared=CAUTIONS, overwrite=True)
    try:
        shipped = xp.load_pack(target, verify_files=True, cautions_declared=CAUTIONS)
    except xp.PackError as exc:
        raise ReconciliationError(f'R-5: the pack was written but does not read back with its pins ({exc}); '
                                  f'{paths.lane_relative(target)} and its arrays are on disk and must not be used') from exc
    return digest, shipped


def _print_report(pack: Mapping[str, Any], digest: str) -> None:
    numbers, display, klass = pack['numbers'], pack['display'], pack['class']
    print('\n--- numbers (as they will appear)')
    for key in sorted(numbers):
        print(f'  {key:<44} {xp.display_text(numbers[key], display[key]):>12}   [{klass[key]}]')
    print('\n--- params')
    for key in sorted(pack['params']):
        print(f'  {key:<44} {pack["params"][key]}')
    print('\n--- reconciliation gates')
    for g in pack['reconciliation']['gates']:
        print(f'  {g["id"]:<4} {g["name"]:<34} observed {json.dumps(g["observed"])[:60]:<62} target '
              f'{json.dumps(g["target"])[:40]:<42} passed {g["passed"]}')
    print('\n--- framework calls')
    for c in pack['calls']:
        ret = c.get('returns')
        shown = {k: ret[k] for k in ('df_ci', 'mean_exists', 'variance_exists', 'delicensed')} if isinstance(ret, dict) else ret
        print(f'  {c["fn"]:<24} {c.get("series", ""):<28} {json.dumps(shown)[:110]}')
    print('\n--- cautions')
    for c in pack['cautions']:
        print(f'  {c["key"]}: {c["text"]}')
    print(f'\npack hash: {digest}')


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Compute the N01 exhibit pack.')
    parser.add_argument('--brief-sha', required=True, help='sha256 of brief.md, pinned by this run')
    parser.add_argument('--imbalance', default=None, help='override the imbalance clean file (tests)')
    parser.add_argument('--dayahead', default=None, help='override the day-ahead clean file (tests)')
    parser.add_argument('--imb-report', default=None)
    parser.add_argument('--da-report', default=None)
    parser.add_argument('--out', default=str(Path(__file__).resolve().parent / 'exhibit_pack.json'))
    args = parser.parse_args(argv)
    try:
        inputs = load_inputs(args.imbalance, args.dayahead, brief_sha=args.brief_sha, imb_report=args.imb_report,
                             da_report=args.da_report)
    except ValidationGateError as exc:
        print(f'REFUSED (validation gate): {exc}')
        return EXIT_VALIDATION
    except ExhibitError as exc:
        if str(exc).startswith('I06'):
            print(f'REFUSED (fonts): {exc}')
            return EXIT_FONTS
        print(f'REFUSED (input): {exc}')
        return EXIT_VALIDATION
    except AdapterError as exc:
        print(f'REFUSED (adapter): {exc}')
        return EXIT_VALIDATION
    except voice_lint.VoiceLintError as exc:
        print(f'REFUSED (voice): {exc}')
        return EXIT_VALIDATION
    except (OSError, ValueError, KeyError, paths.LaneContainmentError, drv.DeriveError,
            drv.RawStoreContainmentError) as exc:                    # a missing or malformed input of any other kind
        print(f'REFUSED (input): {type(exc).__name__}: {exc}')
        return EXIT_VALIDATION
    imb_m = inputs['imb_manifest']
    seed = int(imb_m['last_day'].replace('-', ''))
    print(f'imbalance  : {paths.lane_relative(inputs["imb_path"])} @ {imb_m["sha256"][:12]} ({imb_m["rows"]} rows)')
    print(f'day-ahead  : {paths.lane_relative(inputs["da_path"])} @ {inputs["da_manifest"]["sha256"][:12]} '
          f'({inputs["da_manifest"]["rows"]} rows)')
    print(f'window     : {imb_m["window"][0]} .. {imb_m["window"][1]} (UTC {imb_m["window_utc"][0]} .. {imb_m["window_utc"][1]})')
    print(f'validation : {inputs["validation"]["overall"]} · {inputs["validation"]["report"]}; '
          f'{inputs["validation_dayahead"]["overall"]} · {inputs["validation_dayahead"]["report"]}')
    print(f'snapshots  : {len(inputs["snapshots"]["esett"])} eSett + {len(inputs["snapshots"]["energinet"])} Energinet, '
          f'every one re-hashed against its sidecar')
    print(f'brief      : {paths.lane_relative(inputs["brief_path"])} @ {inputs["brief_sha"][:12]}')
    print(f'seed       : {seed}')
    started = time.perf_counter()
    try:
        computed = compute(inputs, seed=seed)
        pack, arrays = build_pack(inputs, computed, seed=seed, script_path=Path(__file__).resolve())
        digest, shipped = write_outputs(pack, arrays, args.out)
    except ReconciliationError as exc:
        print(f'REFUSED (reconciliation): {exc}')
        return EXIT_RECONCILIATION
    except voice_lint.VoiceLintError as exc:
        print(f'REFUSED (voice): {exc}')
        return EXIT_VALIDATION
    except xp.PackError as exc:                      # validated before any write, so nothing was written
        print(f'REFUSED (pack): {exc}')
        return EXIT_RECONCILIATION
    elapsed = time.perf_counter() - started
    _print_report(shipped, digest)
    print(f'pack       : {paths.lane_relative(Path(args.out))}')
    print(f'arrays     : {len(shipped["arrays"])}')
    print(f'E2 licence : {shipped["params"]["e2_licensed"]} (zones meeting the E2 rule: {shipped["params"]["e2_licensed_zones"] or "none"})')
    print(f'compute    : {elapsed:.1f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
