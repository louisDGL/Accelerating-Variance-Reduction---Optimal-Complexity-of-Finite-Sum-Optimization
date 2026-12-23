#!/usr/bin/env python3
"""When may a computation run remotely on the school's workstations?

The rule, as the owner of the account gave it on 23 Dec 2026 (school holidays are NOT an exception): a computation
started from a remote connection is allowed
  * at night, from 18:00 to 08:00 (local time, Europe/Paris);
  * on Saturdays and Sundays;
  * on public holidays (Whit Monday is left out by caution: it is often a working day; see public_holidays);
  * on the official closure days of the school (the next ones: 25 Dec 2026 to 3 Jan 2027, both included).
At any other time (a working day between 08:00 and 18:00) nothing is computed remotely: no Slurm job and no local
experiment. A computation must have ENDED when the allowed time ends, so the tools keep a margin of MARGIN minutes.
(Working at the machine in person has no time limit; an agent is always remote.)

Usage:
  python3 adam/tools/compute_window.py            # one line: OPEN or CLOSED, and until when; exit 0 if open, 3 if not
  python3 adam/tools/compute_window.py --left     # usable minutes left (margin taken off); exit 3 and prints 0 if none
  python3 adam/tools/compute_window.py --need 30  # exit 0 only if at least 30 usable minutes are left
  python3 adam/tools/compute_window.py --at "2026-12-24 07:55"   # the same for another instant (checks, planning)
  python3 adam/tools/compute_window.py --selftest

As a module: allowed(t), minutes_left(t), usable_minutes(t), closes_at(t), opens_at(t); t is a naive local datetime,
default the present time, read as the time of Paris from the system's time-zone data whatever the variable TZ says.
If these data cannot be loaded the present time is unknown: the tools then answer CLOSED (an explicit t still works,
for checks). No environment variable can open the allowed time; one that hides the time-zone data closes it.
"""
import argparse, datetime, sys

OPEN_HOUR, CLOSE_HOUR = 18, 8        # the night: 18:00 to 08:00
MARGIN = 10                          # minutes kept free before the allowed time ends
# Official closure days of the school, both ends included. Add a period only when the owner of the account gives it.
CLOSURES = [(datetime.date(2026, 12, 25), datetime.date(2027, 1, 3))]

try:
    from zoneinfo import ZoneInfo
    PARIS = ZoneInfo("Europe/Paris")
except Exception:                    # no time-zone data: the present time of Paris is unknown, everything is closed
    PARIS = None
UTC = datetime.timezone.utc


def now():
    """The present time of Paris, or None when the time-zone data cannot be loaded."""
    if PARIS is None:
        return None
    return datetime.datetime.now(PARIS).replace(tzinfo=None)


def _utc(t):
    """Naive local time -> aware UTC time, so that differences are right across a change of clock."""
    if PARIS is None:
        return t.replace(tzinfo=UTC)
    return t.replace(tzinfo=PARIS).astimezone(UTC)


def easter(year):
    """Easter Sunday (Gregorian calendar, anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return datetime.date(year, month, day)


def public_holidays(year):
    """Ten of the eleven national public holidays: eight fixed dates, Easter Monday and Ascension Thursday. Whit
    Monday (Easter + 50 days) is NOT counted: it is a public holiday on which many institutions work, and nobody
    has said that the school is closed that day. Add it only on the word of the owner of the account."""
    e = easter(year)
    D = datetime.date
    return {D(year, 1, 1), e + datetime.timedelta(days=1), D(year, 5, 1), D(year, 5, 8),
            e + datetime.timedelta(days=39), D(year, 7, 14), D(year, 8, 15),
            D(year, 11, 1), D(year, 11, 11), D(year, 12, 25)}


def free_day(d):
    """A day on which remote computing is allowed at any hour."""
    return d.weekday() >= 5 or d in public_holidays(d.year) or any(a <= d <= b for a, b in CLOSURES)


def allowed(t=None):
    t = t or now()
    if t is None:                    # present time unknown
        return False
    return free_day(t.date()) or t.hour < CLOSE_HOUR or t.hour >= OPEN_HOUR


def closes_at(t=None):
    """The next instant at which remote computing stops being allowed (08:00 of the next working day); None if it
    is not allowed at t."""
    t = t or now()
    if t is None or not allowed(t):
        return None
    d = t.date()
    for _ in range(400):
        c = datetime.datetime(d.year, d.month, d.day, CLOSE_HOUR)
        if not free_day(d) and c > t:
            return c
        d += datetime.timedelta(days=1)
    raise RuntimeError("no working day found in 400 days")


def opens_at(t=None):
    """When remote computing is allowed again (18:00 the same day); t itself if it is allowed at t."""
    t = t or now()
    if t is None:
        return None
    return t if allowed(t) else t.replace(hour=OPEN_HOUR, minute=0, second=0, microsecond=0)


def minutes_left(t=None):
    """Whole minutes before the allowed time ends; 0 when computing is not allowed at t."""
    t = t or now()
    if t is None:
        return 0
    c = closes_at(t)
    return 0 if c is None else int((_utc(c) - _utc(t)).total_seconds() // 60)


def usable_minutes(t=None):
    """Minutes a computation started at t may last: the allowed time left minus the margin (never negative)."""
    return max(0, minutes_left(t) - MARGIN)


def selftest():
    T = lambda s: datetime.datetime.strptime(s, "%Y-%m-%d %H:%M")
    cases = [  # instant, allowed, minutes left
        ("2026-12-23 11:00", False, 0),            # Wednesday, working hours
        ("2026-12-23 17:59", False, 0),
        ("2026-12-23 18:00", True, 14 * 60),       # the night opens; it closes on Thursday 24 at 08:00
        ("2026-12-24 07:59", True, 1),
        ("2026-12-24 08:00", False, 0),            # Thursday 24 Dec is a working day
        ("2026-12-24 12:00", False, 0),
        ("2026-12-24 18:00", True, (10 * 24 + 14) * 60),   # then closure days until Sunday 3 Jan: open to Mon 4, 08:00
        ("2026-12-25 12:00", True, (9 * 24 + 20) * 60),
        ("2027-01-03 23:00", True, 9 * 60),
        ("2027-01-04 08:00", False, 0),            # Monday 4 Jan 2027
        ("2027-01-04 18:30", True, 13 * 60 + 30),
        ("2027-01-08 19:00", True, (2 * 24 + 13) * 60),    # Friday evening: open until Monday 08:00
        ("2027-01-09 12:00", True, 44 * 60),       # Saturday
        ("2027-03-29 10:00", True, 22 * 60),       # Easter Monday 2027
        ("2027-05-06 15:00", True, 17 * 60),       # Ascension Thursday 2027; Friday 7 May is a working day
        ("2027-05-17 09:00", False, 0),            # Whit Monday 2027: not counted as a free day (caution)
        ("2027-05-16 20:00", True, 12 * 60),       # the Sunday before it: open until Monday 08:00
        ("2027-01-04 03:00", True, 5 * 60),        # the early morning of a working Monday belongs to the night
        ("2027-02-17 10:00", False, 0),            # school holidays are no exception
    ]
    bad = 0
    for s, a, m in cases:
        t = T(s)
        got = (allowed(t), minutes_left(t))
        ok = got == (a, m)
        bad += not ok
        print(("ok   " if ok else "FAIL ") + f"{s}: allowed {got[0]}, minutes left {got[1]}" + ("" if ok else f" (expected {a}, {m})"))
    t = T("2027-03-27 20:00")                      # Saturday; Monday 29 Mar is Easter Monday: open until Tuesday 08:00
    if PARIS is not None:                          # 60 hours on the clock, one less because the clock moves forward
        ok = minutes_left(t) == 60 * 60 - 60       # on Sunday 28 Mar 2027
        bad += not ok
        print(("ok   " if ok else "FAIL ") + f"2027-03-27 20:00 (change of clock): minutes left {minutes_left(t)}")
    assert easter(2027) == datetime.date(2027, 3, 28) and easter(2026) == datetime.date(2026, 4, 5)
    print("selftest:", "all cases pass" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", action="store_true"); ap.add_argument("--need", type=int, default=None)
    ap.add_argument("--at", default=None); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    t = datetime.datetime.strptime(a.at, "%Y-%m-%d %H:%M") if a.at else now()
    if t is None:
        print("0" if a.left else "CLOSED: the time-zone data of this machine cannot be loaded, so the present time "
              "of Paris is unknown; nothing is computed.")
        sys.exit(3)
    u = usable_minutes(t)
    if a.left:
        print(u); sys.exit(0 if u > 0 else 3)
    if a.need is not None:
        ok = u >= a.need
        print(f"{'yes' if ok else 'no'}: {u} usable minutes left, {a.need} needed"); sys.exit(0 if ok else 3)
    if allowed(t):
        c = closes_at(t)
        print(f"OPEN at {t:%Y-%m-%d %H:%M}: remote computing is allowed until {c:%A %Y-%m-%d %H:%M}; a computation "
              f"started now must end within {u} minutes ({MARGIN} minutes of margin).")
        sys.exit(0 if u > 0 else 3)
    print(f"CLOSED at {t:%Y-%m-%d %H:%M}: no remote computation (no Slurm job, no local experiment) before "
          f"{opens_at(t):%A %Y-%m-%d %H:%M}.")
    sys.exit(3)


if __name__ == "__main__":
    main()
