"""Delivery-day calendar of the Nordic coupled market.

The delivery day runs in CET/CEST for SE3, SE4, DK1 and NO2 (Europe/Stockholm) and in EET/EEST
for FI (Europe/Helsinki). This module holds:
  - clock-change days for 2024-2026 listed by hand (CLOCK_CHANGE_DAYS), answered from the table
    only, plus verify_against_tz() to check the table against zoneinfo (a census built with
    zoneinfo shouldn't be checked by zoneinfo);
  - the market rule dates as UTC constants with their local reading, plus
    verify_constants_against_tz() to check that each local reading converts to its constant;
  - the regime of an instant (regime_of, half-open on UTC instants), FI's split of R3
    (regime_fi) and the 15-minute sensitivity window (in_r2b);
  - the closed-form hour census (expected_hours) and the hand-typed counts (EXPECTED_HOURS),
    which must agree;
  - local day, month and hour helpers, the English month table and the date labels.

Standard library only, reads no data.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Tuple, Union
from zoneinfo import ZoneInfo

UTC = timezone.utc
CET_NAME, EET_NAME = 'Europe/Stockholm', 'Europe/Helsinki'
CET = ZoneInfo(CET_NAME)            # SE3, SE4, DK1, NO2: one zone object
EET = ZoneInfo(EET_NAME)            # FI
ZONES = ('SE3', 'SE4', 'DK1', 'NO2', 'FI')
ENERGINET_ZONES = ('SE3', 'SE4', 'DK1', 'NO2')
TZ_NAME_OF_ZONE: Dict[str, str] = {'SE3': CET_NAME, 'SE4': CET_NAME, 'DK1': CET_NAME, 'NO2': CET_NAME,
                                   'FI': EET_NAME}
TZ_OF_ZONE: Dict[str, ZoneInfo] = {z: ZoneInfo(n) for z, n in TZ_NAME_OF_ZONE.items()}
PERIOD = timedelta(minutes=15)
PERIOD_MINUTES = 15

# Last Sunday of March = 23 hours (92 periods); last Sunday of October = 25 hours (100 periods).
# EU summer time switches at 01:00 UTC in both zones, so the dates are the same for CET and EET.
CLOCK_CHANGE_DAYS: Dict[date, int] = {
    date(2024, 3, 31): 23, date(2024, 10, 27): 25,
    date(2025, 3, 30): 23, date(2025, 10, 26): 25,
    date(2026, 3, 29): 23, date(2026, 10, 25): 25,
}
COVERAGE: Tuple[date, date] = (date(2024, 1, 1), date(2026, 12, 31))

DayLike = Union[date, str]
InstantLike = Union[datetime, str]


class CalendarCoverageError(ValueError):
    """A day outside the hand-enumerated coverage (C01), or an instant outside the window (C03)."""


def _utc(y: int, m: int, d: int, h: int = 0) -> datetime:
    return datetime(y, m, d, h, tzinfo=UTC)


# ------------------------------------------------------------------ market rule dates
EAM_GO_LIVE = _utc(2025, 3, 4, 12)              # 4 Mar 2025 13:00 CET
IMBALANCE_PRICE_15M = _utc(2025, 3, 18, 23)     # 19 Mar 2025 00:00 CET
DAY_AHEAD_15M = _utc(2025, 9, 30, 22)           # 1 Oct 2025 00:00 CEST
MANUAL_CORRECTIONS_END = _utc(2025, 12, 7, 23)  # 8 Dec 2025 00:00 CET
FI_PRICE_FORMULA = _utc(2026, 5, 31, 21)        # 1 Jun 2026 00:00 Helsinki (EEST, UTC+3)
WINDOW_START = _utc(2023, 12, 31, 23)           # 1 Jan 2024 00:00 CET
WINDOW_END = _utc(2026, 9, 30, 22)              # 1 Oct 2026 00:00 CEST, exclusive

# name -> (UTC instant, local wall-clock reading, the zone the reading is in, source)
CONSTANTS: Dict[str, Tuple[datetime, datetime, str, str]] = {
    'EAM_GO_LIVE': (EAM_GO_LIVE, datetime(2025, 3, 4, 13, 0), CET_NAME,
                    'eSett open data warning; Statnett 12 Feb 2025'),
    'IMBALANCE_PRICE_15M': (IMBALANCE_PRICE_15M, datetime(2025, 3, 19, 0, 0), CET_NAME,
                            'Fingrid 10 Mar 2025; verified in the data'),
    'DAY_AHEAD_15M': (DAY_AHEAD_15M, datetime(2025, 10, 1, 0, 0), CET_NAME,
                      'OTE for the MCSC, 12 Sep 2025; verified in the data'),
    'MANUAL_CORRECTIONS_END': (MANUAL_CORRECTIONS_END, datetime(2025, 12, 8, 0, 0), CET_NAME,
                               'Nordic Balancing Model, Dec 2025'),
    'FI_PRICE_FORMULA': (FI_PRICE_FORMULA, datetime(2026, 6, 1, 0, 0), EET_NAME, 'Fingrid; FI only'),
    'WINDOW_START': (WINDOW_START, datetime(2024, 1, 1, 0, 0), CET_NAME, 'design choice'),
    'WINDOW_END': (WINDOW_END, datetime(2026, 10, 1, 0, 0), CET_NAME, 'design choice: last closed month (exclusive)'),
}

REGIMES = ('R1', 'R2', 'R3')
FI_R3_SPLIT = ('R3a', 'R3b')
# The regime boundaries in order, for a vectorised caller: an instant t maps to the label of the last
# boundary b with b <= t (half-open intervals); before the first or at/after WINDOW_END it is outside.
BOUNDARIES: Tuple[Tuple[datetime, str], ...] = (
    (WINDOW_START, 'R1'), (EAM_GO_LIVE, 'transition'), (IMBALANCE_PRICE_15M, 'R2'),
    (MANUAL_CORRECTIONS_END, 'R3'))

# typed by hand: the closed form below must reproduce every one
EXPECTED_HOURS: Dict[str, int] = {'R1': 10285, 'transition': 347, 'R2': 6336, 'R3': 7127, 'window': 24095,
                                  'R2b': 1633, 'R3a_FI': 4198, 'R3b_FI': 2929}
EXPECTED_PERIODS: Dict[str, int] = {'R2b': 6532, 'R3': 28508}

# the two FI local days that the CET-defined window cuts (checked by window_periods)
EDGE_PARTIALS: Dict[Tuple[str, date], int] = {('FI', date(2024, 1, 1)): 92, ('FI', date(2026, 10, 1)): 4}
FIRST_WITHIN_HOUR_VARIATION_LOCAL = date(2025, 3, 19)   # the imbalance price at 15 minutes

MONTHS_EN = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
# the four date labels, typed by hand; date_labels() derives them from the constants
DATE_LABELS_BRIEF: Dict[str, str] = {'EAM_GO_LIVE': '4 Mar 2025', 'IMBALANCE_PRICE_15M': '19 Mar 2025',
                                     'DAY_AHEAD_15M': '1 Oct 2025', 'MANUAL_CORRECTIONS_END': '8 Dec 2025'}
FIRST_DAY = date(2024, 1, 1)
LAST_DAY = date(2026, 9, 30)


# ------------------------------------------------------------------ helpers
def _as_date(d: DayLike) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d)[:10])


def _as_utc(t: InstantLike) -> datetime:
    """An aware instant in UTC. A naive datetime or an ISO string without offset is read as UTC."""
    if isinstance(t, str):
        t = datetime.fromisoformat(t.replace('Z', '+00:00'))
    if not isinstance(t, datetime):
        t = t.to_pydatetime()                   # a pandas Timestamp
    if t.tzinfo is None:
        return t.replace(tzinfo=UTC)
    return t.astimezone(UTC)


def tz_of(zone: str) -> ZoneInfo:
    if zone not in TZ_OF_ZONE:
        raise KeyError(f'not one of the Nordic zones here: {zone!r} (zones: {ZONES})')
    return TZ_OF_ZONE[zone]


def local_midnight_utc(d: DayLike, tz: ZoneInfo) -> datetime:
    """UTC instant of 00:00 local on the day."""
    day = _as_date(d)
    return datetime(day.year, day.month, day.day, tzinfo=tz).astimezone(UTC)


def hours_in_day_tz(d: DayLike, tz: ZoneInfo) -> int:
    """The independent derivation: next local midnight minus this one, in hours."""
    day = _as_date(d)
    return int(round((local_midnight_utc(day + timedelta(days=1), tz)
                      - local_midnight_utc(day, tz)).total_seconds() / 3600))


def hours_in_day(d: DayLike) -> int:
    """23, 24 or 25 from the hand table. Outside COVERAGE it raises C01 and names the days to add."""
    day = _as_date(d)
    if not COVERAGE[0] <= day <= COVERAGE[1]:
        year_days = [date(day.year, 1, 1) + timedelta(days=i) for i in range(366)]
        changes = [(x.isoformat(), hours_in_day_tz(x, CET)) for x in year_days
                   if x.year == day.year and hours_in_day_tz(x, CET) != 24]
        raise CalendarCoverageError(
            f'C01: {day.isoformat()} is outside the enumerated coverage {COVERAGE[0].isoformat()}..'
            f'{COVERAGE[1].isoformat()}; extend CLOCK_CHANGE_DAYS and COVERAGE (zoneinfo lists {changes})')
    return CLOCK_CHANGE_DAYS.get(day, 24)


def periods_in_day(d: DayLike) -> int:
    """92, 96 or 100 settlement periods of 15 minutes in a whole local day (same days in CET and EET)."""
    return 4 * hours_in_day(d)


def verify_against_tz() -> List[Tuple[str, str, int, int]]:
    """Every (zone object, day) in COVERAGE where the hand table and zoneinfo disagree. Target: []."""
    out = []
    for name, tz in ((CET_NAME, CET), (EET_NAME, EET)):
        day = COVERAGE[0]
        while day <= COVERAGE[1]:
            table, actual = CLOCK_CHANGE_DAYS.get(day, 24), hours_in_day_tz(day, tz)
            if table != actual:
                out.append((name, day.isoformat(), table, actual))
            day += timedelta(days=1)
    return out


def verify_constants_against_tz() -> List[Tuple[str, str, str]]:
    """Every constant whose local reading, converted through zoneinfo, is not its UTC instant. Target: []."""
    out = []
    for name, (instant, local, tz_name, _source) in CONSTANTS.items():
        converted = local.replace(tzinfo=ZoneInfo(tz_name)).astimezone(UTC)
        if converted != instant:
            out.append((name, instant.isoformat(), converted.isoformat()))
    return out


# ------------------------------------------------------------------ regimes
def regime_of(t: InstantLike) -> str:
    """'R1', 'transition', 'R2' or 'R3' for an instant inside [WINDOW_START, WINDOW_END); C03 outside."""
    u = _as_utc(t)
    if not WINDOW_START <= u < WINDOW_END:
        raise CalendarCoverageError(f'C03: {u.isoformat()} lies outside the window '
                                    f'[{WINDOW_START.isoformat()}, {WINDOW_END.isoformat()})')
    label = BOUNDARIES[0][1]
    for start, name in BOUNDARIES:
        if u >= start:
            label = name
    return label


def regime_fi(t: InstantLike) -> str:
    """FI's regime: R3 splits at FI_PRICE_FORMULA into R3a and R3b; every other regime as `regime_of`."""
    r = regime_of(t)
    if r != 'R3':
        return r
    return 'R3a' if _as_utc(t) < FI_PRICE_FORMULA else 'R3b'


def in_r2b(t: InstantLike) -> bool:
    """R2b, the first part of the 15-minute sensitivity: [DAY_AHEAD_15M, MANUAL_CORRECTIONS_END)."""
    u = _as_utc(t)
    return DAY_AHEAD_15M <= u < MANUAL_CORRECTIONS_END


def _hours(a: datetime, b: datetime) -> int:
    seconds = (b - a).total_seconds()
    if seconds % 3600:
        raise ValueError(f'C04: {a.isoformat()}..{b.isoformat()} is not a whole number of hours')
    return int(seconds // 3600)


def expected_hours() -> Dict[str, int]:
    """The hour census in closed form, from the constants alone (UTC differences carry every clock change)."""
    return {'R1': _hours(WINDOW_START, EAM_GO_LIVE), 'transition': _hours(EAM_GO_LIVE, IMBALANCE_PRICE_15M),
            'R2': _hours(IMBALANCE_PRICE_15M, MANUAL_CORRECTIONS_END),
            'R3': _hours(MANUAL_CORRECTIONS_END, WINDOW_END), 'window': _hours(WINDOW_START, WINDOW_END),
            'R2b': _hours(DAY_AHEAD_15M, MANUAL_CORRECTIONS_END),
            'R3a_FI': _hours(MANUAL_CORRECTIONS_END, FI_PRICE_FORMULA), 'R3b_FI': _hours(FI_PRICE_FORMULA, WINDOW_END)}


def census_mismatches() -> Dict[str, Tuple[int, int]]:
    """Every count where the closed form and the hand-typed literal differ. Target: {}."""
    closed = expected_hours()
    out = {k: (closed[k], v) for k, v in EXPECTED_HOURS.items() if closed[k] != v}
    periods = {'R2b': 4 * closed['R2b'], 'R3': 4 * closed['R3']}
    out.update({f'{k}_periods': (periods[k], v) for k, v in EXPECTED_PERIODS.items() if periods[k] != v})
    return out


# ------------------------------------------------------------------ local days, months, labels
def local_date(t: InstantLike, zone: str) -> date:
    return _as_utc(t).astimezone(tz_of(zone)).date()


def local_hour(t: InstantLike, zone: str) -> int:
    return _as_utc(t).astimezone(tz_of(zone)).hour


def local_month(t: InstantLike, zone: str) -> str:
    """'YYYY-MM' of the instant's local delivery day in the zone's time zone."""
    return local_date(t, zone).strftime('%Y-%m')


def window_periods(d: DayLike, zone: str) -> int:
    """The 15-minute periods of a local delivery day that fall inside [WINDOW_START, WINDOW_END)."""
    day, tz = _as_date(d), tz_of(zone)
    start = max(local_midnight_utc(day, tz), WINDOW_START)
    end = min(local_midnight_utc(day + timedelta(days=1), tz), WINDOW_END)
    return max(0, int((end - start) / PERIOD))


def local_days(zone: str) -> List[date]:
    """Every local delivery day of the zone that holds at least one period of the window, in order."""
    tz = tz_of(zone)
    day, last = WINDOW_START.astimezone(tz).date(), (WINDOW_END - PERIOD).astimezone(tz).date()
    out = []
    while day <= last:
        out.append(day)
        day += timedelta(days=1)
    return out


def edge_partials(zone: str) -> Dict[date, int]:
    """The local days of the zone that the window cuts, with their periods inside it (CET zones: none)."""
    out = {}
    for day in local_days(zone):
        inside = window_periods(day, zone)
        if inside != periods_in_day(day):
            out[day] = inside
    return out


def edge_mismatches() -> Dict[str, Dict[str, int]]:
    """Every zone whose computed edge partials differ from EDGE_PARTIALS. Target: {}."""
    out = {}
    for zone in ZONES:
        computed = {(zone, d): n for d, n in edge_partials(zone).items()}
        declared = {k: v for k, v in EDGE_PARTIALS.items() if k[0] == zone}
        if computed != declared:
            out[zone] = {d.isoformat(): n for (_, d), n in computed.items()}
    return out


def month_keys() -> List[str]:
    """The 33 local calendar months, Jan 2024 to Sep 2026 ('YYYY-MM')."""
    out, (y, m) = [], (FIRST_DAY.year, FIRST_DAY.month)
    while (y, m) <= (LAST_DAY.year, LAST_DAY.month):
        out.append(f'{y:04d}-{m:02d}')
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def month_label(key: str) -> str:
    """'2024-01' -> 'Jan 2024' (the fixed English month table)."""
    return f'{MONTHS_EN[int(key[5:7]) - 1]} {key[:4]}'


def day_label(d: DayLike) -> str:
    """A date as the images print it: '1 Jan 2024' (no leading zero, the fixed English month table)."""
    day = _as_date(d)
    return f'{day.day} {MONTHS_EN[day.month - 1]} {day.year}'


def date_labels() -> Dict[str, str]:
    """The four hairline labels, derived from the constants' local readings."""
    return {name: day_label(CONSTANTS[name][1]) for name in DATE_LABELS_BRIEF}


def label_mismatches() -> Dict[str, Tuple[str, str]]:
    derived = date_labels()
    return {k: (derived[k], v) for k, v in DATE_LABELS_BRIEF.items() if derived[k] != v}


def self_check() -> Dict[str, object]:
    """Every check in this module at once; each value must be empty for the calendar to be used."""
    return {'verify_against_tz': verify_against_tz(), 'verify_constants_against_tz': verify_constants_against_tz(),
            'census_mismatches': census_mismatches(), 'label_mismatches': label_mismatches(),
            'edge_mismatches': edge_mismatches()}


if __name__ == '__main__':
    import json
    result = self_check()
    print(json.dumps(result, indent=2))
    print('expected_hours:', expected_hours())
    print('edge partials:', {z: {d.isoformat(): n for d, n in edge_partials(z).items()} for z in ZONES})
    print('local days per zone:', {z: len(local_days(z)) for z in ZONES})
    print('month keys:', len(month_keys()), month_keys()[0], '..', month_keys()[-1])
    print('date labels:', date_labels())
    raise SystemExit(0 if not any(result.values()) else 3)
