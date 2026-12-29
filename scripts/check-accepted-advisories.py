"""Check the advisories that deny.toml and .cargo/audit.toml accept.

Each row of `[advisories] ignore` in deny.toml gives its reason as
`<crate>: <why it is accepted>; read again by YYYY-MM-DD`. The check fails on a
row without that form, on a row whose date has passed, and when the two files
do not accept the same RUSTSEC ids.
"""

import datetime
import re
import sys
import tomllib
from pathlib import Path

REASON = re.compile(r"\S+: .+; read again by (\d{4}-\d{2}-\d{2})")


def read_again_by(row) -> datetime.date | None:
    match = REASON.fullmatch(row.get("reason", "")) if isinstance(row, dict) else None
    try:
        return datetime.date.fromisoformat(match[1]) if match else None
    except ValueError:
        return None


def problems(deny: dict, audit: dict, today: datetime.date) -> list[str]:
    found, ids = [], set()
    for row in deny["advisories"].get("ignore", []):
        name = row.get("id") or row.get("crate") if isinstance(row, dict) else row
        if str(name).startswith("RUSTSEC-"):
            ids.add(name)
        date = read_again_by(row)
        if date is None:
            found.append(f"{name}: write its reason as '<crate>: <why>; read again by YYYY-MM-DD'")
        elif date < today:
            found.append(f"{name}: was to be read again by {date}")
    for name in sorted(ids ^ set(audit["advisories"].get("ignore", []))):
        found.append(f"{name}: accepted in only one of deny.toml and .cargo/audit.toml")
    return found


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    deny, audit = (
        tomllib.loads((root / name).read_text(encoding="utf-8"))
        for name in ("deny.toml", ".cargo/audit.toml")
    )
    found = problems(deny, audit, datetime.datetime.now(datetime.timezone.utc).date())
    for line in found:
        print(f"::error file=deny.toml::{line}")
    print(f"accepted advisories: {len(deny['advisories'].get('ignore', []))}, problems: {len(found)}")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
