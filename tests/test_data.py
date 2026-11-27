import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pandas as pd, itertools
from common import ROOT, LABELS, text_hash
F = ["source_pool", "source_refine", "source_select", "source_test", "target_financial_phrasebank"]
COLS = ["id", "text", "original_label", "label", "label_name", "domain", "original_split", "text_hash"]


def load(n): return pd.read_csv(ROOT / f"data/{n}.csv", encoding="utf-8")


def test_schema_ids_labels_text():
    for n in F:
        d = load(n); assert list(d.columns) == COLS and d.id.is_unique and d.text.notna().all()
        assert (d.label_name == d.label.map(dict(enumerate(LABELS)))).all() and (d.text.map(text_hash) == d.text_hash).all()
        assert d.text_hash.is_unique


def test_sizes_balance_and_splits():
    exp = {"source_pool": 900, "source_refine": 300, "source_select": 300, "source_test": 900}
    for n, k in exp.items():
        d = load(n); assert len(d) == k and (d.label.value_counts() == k // 3).all()
    assert set(load("source_pool").original_split) == {"train"} and set(load("source_test").original_split) == {"test"}
    assert set(load("source_refine").original_split) == set(load("source_select").original_split) == {"validation"}


def test_no_overlap():
    for a, b in itertools.combinations(F, 2):
        assert not set(load(a).id) & set(load(b).id) and not set(load(a).text_hash) & set(load(b).text_hash)
