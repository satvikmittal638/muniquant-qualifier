"""Load only the reviewed client in api-guide, never Python from a dataset."""

import importlib.util
import sys

from .common import CLIENT

spec = importlib.util.spec_from_file_location("official_muniquant", CLIENT)
official = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = official
spec.loader.exec_module(official)
