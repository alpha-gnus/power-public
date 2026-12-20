"""Delivery-day calendar for the Italian day-ahead market (Europe/Rome).

Hour ordinals 1..25, clock-change days listed by hand, no closures (the auction runs every
calendar day), and the date from which hourly prices are means of four quarter-hours.

Why a hand table and not zoneinfo: the parser already used zoneinfo to build `hours_in_day`, so
checking that column against zoneinfo would check zoneinfo against itself. `hours_in_day()`
answers from the table only and raises outside it; `verify_against_tz()` is the separate check
that the table agrees with zoneinfo.

Standard library only.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Tuple, Union
from zoneinfo import ZoneInfo

ROME = ZoneInfo('Europe/Rome')
MTU_BREAK_DATE = date(2025, 10, 1)      # from this delivery day an hourly price is the mean of four quarter-hours
MTU_BREAK_ISO = MTU_BREAK_DATE.isoformat()

# Last Sunday of March = 23 hours; last Sunday of October = 25 hours.
CLOCK_CHANGE_DAYS: Dict[date, int] = {
    date(2024, 3, 31): 23, date(2024, 10, 27): 25,
    date(2025, 3, 30): 23, date(2025, 10, 26): 25,
    date(2026, 3, 29): 23, date(2026, 10, 25): 25,
}
COVERAGE: Tuple[date, date] = (date(2024, 1, 1), date(2026, 12, 31))

DayLike = Union[date, str]


class CalendarCoverageError(ValueError):
    """A delivery day outside the hand table: extend the table, don't guess."""


def _as_date(d: DayLike) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d)[:10])


def hours_in_day_tz(d: DayLike) -> int:
    """Independent derivation: next civil midnight minus this one, in UTC."""
    day = _as_date(d)
    return int(round((local_midnight_utc(day + timedelta(days=1)) - local_midnight_utc(day)).total_seconds() / 3600))


def local_midnight_utc(d: DayLike) -> datetime:
    """UTC instant of 00:00 Europe/Rome on the delivery day (the anchor of Ora 1)."""
    day = _as_date(d)
    return datetime(day.year, day.month, day.day, tzinfo=ROME).astimezone(timezone.utc)


def hours_in_day(d: DayLike) -> int:
    """23, 24 or 25 from the hand table. Outside COVERAGE it raises and names the days to add."""
    day = _as_date(d)
    if not COVERAGE[0] <= day <= COVERAGE[1]:
        year_days = [date(day.year, 1, 1) + timedelta(days=i) for i in range(366)]
        changes = [(x.isoformat(), hours_in_day_tz(x)) for x in year_days
                   if x.year == day.year and hours_in_day_tz(x) != 24]
        raise CalendarCoverageError(
            f'C01: {day.isoformat()} is outside the enumerated coverage '
            f'{COVERAGE[0].isoformat()}..{COVERAGE[1].isoformat()}; '
            f'extend CLOCK_CHANGE_DAYS and COVERAGE (zoneinfo lists {changes} for {day.year})')
    return CLOCK_CHANGE_DAYS.get(day, 24)


def hour_local(ora: int, hours: int) -> int:
    """Local wall-clock hour (0..23) of the ordinal `ora` on a day of `hours` hours.

    24: ora-1.  23 (spring): 02:00 does not exist, so ora 3 is 03:00.
    25 (autumn): 02:00 occurs twice, so ora 3 and ora 4 are both 02:00."""
    if hours not in (23, 24, 25) or not 1 <= ora <= hours:
        raise ValueError(f'C02: ora {ora} is not valid on a {hours}-hour day')
    if hours == 24:
        return ora - 1
    if hours == 23:
        return ora - 1 if ora <= 2 else ora
    return ora - 1 if ora <= 3 else ora - 2


def verify_against_tz() -> List[Tuple[str, int, int]]:
    """Every day in COVERAGE where the hand table and zoneinfo disagree. Target: []."""
    out, day = [], COVERAGE[0]
    while day <= COVERAGE[1]:
        table, tz = CLOCK_CHANGE_DAYS.get(day, 24), hours_in_day_tz(day)
        if table != tz:
            out.append((day.isoformat(), table, tz))
        day += timedelta(days=1)
    return out
