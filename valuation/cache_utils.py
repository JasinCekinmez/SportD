"""Cache provenance checks shared by curation scripts."""
import glob
import hashlib
import os
import pickle

import bench_config

STACK_PATH = bench_config.STACK_PATH


def stack_hash(path=STACK_PATH):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_cache_checked(path, expected_hash=None):
    if expected_hash is None:
        expected_hash = stack_hash()
    data = pickle.load(open(path, "rb"))
    found = data.get("stack_hash")
    if found is None:
        raise SystemExit(f"{path}: missing stack_hash; rebuild caches with current stack.pkl")
    if found != expected_hash:
        raise SystemExit(f"{path}: stale stack_hash {found[:12]} != current {expected_hash[:12]}")
    return data


def iter_caches_checked(pattern=None):
    expected = stack_hash()
    for path in sorted(glob.glob(pattern or bench_config.CACHE_GLOB)):
        yield path, load_cache_checked(path, expected)


def require_cache_dir(path=None):
    path = path or bench_config.CACHES
    if not os.path.isdir(path):
        raise SystemExit(f"{path}/ is missing; run driver.py first")
