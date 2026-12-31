"""Read-only check for the dedicated qualifier bot. No credentials in output."""

from datetime import datetime

from challenges.challenge_03.bot.access import retrieve
from challenges.challenge_03.bot.live import NAME, connection
from harness.bot import URL, preflight
from harness.client import official

from .extensions.priority import NAME as RULE
from .my_bot import FIRST, match_history, validate


def status(full=True):
    key = retrieve(NAME)
    if not key:
        raise RuntimeError("Missing dedicated credential")
    with connection(key) as http:
        c = official.Client(URL, key, http=http, retries=0)
        team = c.request("GET", "/team")
        a = c.account()
        m = c.market()
        when = team.get("live_at")
        print(
            "Active",
            team.get("active"),
            team.get("phase"),
            "start",
            datetime.fromtimestamp(when).astimezone().isoformat() if when else None,
            "market",
            m.get("state"),
            m.get("step"),
            "first/next",
            (m.get("qualifier") or {}).get("next_bar"),
        )
        print(
            "Key for",
            (a.get("bot") or {}).get("name"),
            "team lots",
            a.get("position"),
            "equity",
            a.get("equity"),
            "trades",
            a.get("trades"),
        )
        resp = c.request("GET", "/bots")
        bots = resp if isinstance(resp, list) else resp["bots"]
        print([{k: t.get(k) for k in ("name", "active", "online", "position")} for t in bots])
        if full and team.get("phase") == "analysis":
            validate(RULE)
            match_history(http, team["active"])
            print("Both history files match")
            preflight(team, m, a, team["active"], FIRST)
            print("Preflight passed")


if __name__ == "__main__":
    import sys

    status("--brief" not in sys.argv)
