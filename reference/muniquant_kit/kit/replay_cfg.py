"""Replay the last N days of a history through the live code with the config-driven strategy:
    python -P replay_cfg.py <history folder> <config.json> [days]"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bot, strategy_cfg
cfg = json.loads(Path(sys.argv[2]).read_text())
class S(strategy_cfg.Strategy):
    def __init__(self): super().__init__(cfg)
strategy_cfg.Strategy = S; strategy_cfg.NAME = "cfg:" + Path(sys.argv[2]).name
bot.ST = strategy_cfg
bot.run_replay(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 170)
