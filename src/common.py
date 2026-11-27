"""Shared helpers: paths, config loading, hashing, JSON/CSV IO."""
import hashlib, json, re, yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["negative", "neutral", "positive"]


def load_yaml(path):
    with open(ROOT / path if not Path(path).is_absolute() else path) as f:
        return yaml.safe_load(f)


def norm_text(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def text_hash(t):
    return hashlib.sha1(norm_text(t).encode("utf-8")).hexdigest()[:16]


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def load_json(path):
    with open(path) as f:
        return json.load(f)
