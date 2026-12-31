import hashlib
import json
import math
import os
import re
import tomllib
import uuid
from importlib.metadata import version
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
ROUNDS = ROOT / "rounds"
PRACTICE = ROOT / "practice_chall" / "muniquant_qualifier_history"
CLIENT = ROOT / "api-guide" / "raw" / "muniquant_client.py"
CONFIG = tomllib.loads((PACKAGE / "qualifier.toml").read_text())
MARKET = CONFIG["market"]
RESEARCH = CONFIG["research"]
BARS = MARKET["days"] * MARKET["hours"]


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(clean(data), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def release():
    files = [p for p in PACKAGE.rglob("*") if p.suffix in (".py", ".toml", ".html")]
    return digest({str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files + [CLIENT]})


def versions():
    return {
        p: version(p)
        for p in ("numpy", "pandas", "scipy", "scikit-learn", "plotly", "httpx", "websockets")
    }


def safe_id(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,100}", name):
        raise ValueError("Invalid challenge or run identifier")
    return name


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    if not isinstance(data, (bytes, str)):
        data = json.dumps(clean(data), indent=2, allow_nan=False)
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text())


def append(path, item):
    with path.open("a") as out:
        out.write(json.dumps(clean(item), allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())
