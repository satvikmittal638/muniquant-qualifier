"""Check the dedicated website identity without calling any trading endpoint."""

import argparse
import getpass
import json
import time

from harness.bot import URL, preflight, sender_lock
from harness.client import official
from harness.clock import grouped, merge_news
from harness.common import read

from .live import (
    CHALLENGE,
    FIRST,
    NAME,
    OUT,
    Dispatcher,
    checked_plan,
    connection,
    ensure_free,
    named_key,
    readiness_id,
    time_offset,
)


def probe(register=False):
    h, _ = checked_plan()
    proof = read(OUT / "mock.json")
    if not proof["passed"] or proof["id"] != readiness_id():
        raise ValueError("Run offline rehearsal first")
    personal = getpass.getpass("Personal credential: ")
    with sender_lock(), connection(personal) as transport:
        master = official.Client(URL, personal, http=transport, retries=0)
        team = master.request("GET", "/team")
        m = master.market()
        a = master.account()
        print("Challenge", team["active"], team["phase"], m["state"], m["step"], flush=True)
        if (
            team["active"] != CHALLENGE
            or team["phase"] != "analysis"
            or m["state"] != "ready"
            or m["qualifier"]["next_bar"] != FIRST
            or a["position"]
            or a["open_orders"]
            or a["trades"]
        ):
            raise ValueError("Not an idle analysis session")
        bots = ensure_free(master, NAME)
        names = [b["name"] for b in bots]
        if register and NAME not in names:
            named_key(master, bots, create=True)
            bots = ensure_free(master, NAME)
            print("Registered and verified Keychain storage", NAME, flush=True)
        key = named_key(master, bots, create=False)
        with connection(key) as transport2:
            bot = official.Client(URL, key, http=transport2, retries=0)
            account = bot.account()
            preflight(team, bot.market(), account, CHALLENGE, FIRST)
            if account["bot"]["name"] != NAME:
                raise ValueError("Wrong identity")
            print("Dedicated REST account", NAME, "active", account["bot"]["active"], flush=True)
            time_offset(bot)
            snapshot = None
            authenticated = False
            with bot._connect("/ws/market") as ws:
                ws.send(json.dumps({"type": "auth", "key": key}))
                deadline = time.monotonic() + 10
                while not authenticated or snapshot is None:
                    msg = json.loads(ws.recv(timeout=max(0.01, deadline - time.monotonic())))
                    if msg["type"] == "auth":
                        if not msg["ok"]:
                            raise ValueError("WebSocket authentication failed")
                        authenticated = True
                    elif msg["type"] == "snapshot":
                        snapshot = msg
                if snapshot["step"] != -1 or snapshot["state"] != "ready":
                    raise ValueError("Round no longer ready")
                initial = merge_news(
                    grouped(h.news).get(FIRST, []),
                    [e for e in snapshot.get("news", []) if e.get("tradable_from_bar") == FIRST],
                )
                engine = Dispatcher(bot, h, FIRST, initial, account, lambda row: None, False)
                print(
                    "WebSocket authenticated, snapshot",
                    snapshot["state"],
                    "step",
                    snapshot["step"],
                    "policy ready",
                    engine.model.bar,
                    flush=True,
                )
                b = next(b for b in ensure_free(master, NAME) if b["name"] == NAME)
                print(
                    {k: b[k] for k in ("name", "active", "online", "position", "trades")},
                    flush=True,
                )
                if not (b["online"] and b["active"]) or b["trades"] or b["position"]:
                    raise ValueError("Website status mismatch")
    print("Disconnected. No orders submitted.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--register", action="store_true")
    probe(p.parse_args().register)
