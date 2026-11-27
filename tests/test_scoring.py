import sys, inspect
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np, pandas as pd, pytest, torch
from scoring import Scorer, macro_metrics
from common import ROOT, LABELS

DEMOS = [("great day #happy", "positive"), ("meh whatever", "neutral"), ("worst service ever", "negative")]
INSTR = "Classify the sentiment as negative, neutral, or positive."


@pytest.fixture(scope="module")
def sc():
    return Scorer("test_tmp")


@pytest.fixture(scope="module")
def items():
    d = pd.read_csv(ROOT / "data/source_refine.csv").sample(12, random_state=0)
    return list(zip(d.id, d.text))


def test_frozen(sc):
    assert sc.trainable_params == 0 and not sc.model.training
    assert all(not p.requires_grad for p in sc.model.parameters())


def test_label_tokenization_in_context(sc, items):
    assert sc.answer_lens == [1, 1, 1]                       # lengths recorded; all single token here
    for demos in ([], DEMOS):
        pre = sc.prefix_ids(INSTR, demos, items[0][1])
        for l, a in zip(LABELS, sc.answer_ids):
            s = sc.tok.apply_chat_template(sc.messages(INSTR, demos, items[0][1]), tokenize=False, add_generation_prompt=True) + l
            full = sc.tok(s, add_special_tokens=False).input_ids
            assert full[:len(pre)] == pre and full[len(pre):] == a   # prefix tokens unchanged, answer = standalone tokens


def test_manual_vs_hf_teacher_forced_loss(sc, items):
    pre = sc.prefix_ids(INSTR, DEMOS, items[0][1])
    gen = sc.score_general([pre], batch_size=1)[0]
    for k, a in enumerate(sc.answer_ids):
        ids = torch.tensor([pre + a], device=sc.device)
        labels = ids.clone(); labels[:, :len(pre)] = -100          # HF shifts internally; loss = mean NLL over answer tokens
        with torch.no_grad():
            loss = sc.model(input_ids=ids, labels=labels).loss.item()
        assert abs(-loss * len(a) - gen[k]) < 1e-3, (k, loss, gen[k])


def test_single_vs_batched_and_padding(sc, items):
    prefs = [sc.prefix_ids(INSTR, DEMOS, t) for _, t in items]
    assert len(set(map(len, prefs))) > 3                          # genuinely different lengths -> padding exercised
    singles = np.stack([sc._fast([p])[0] for p in prefs])
    batched = sc._fast(prefs)
    assert np.abs(singles - batched).max() < 2e-3
    gen = sc.score_general(prefs, batch_size=5)
    assert np.abs(gen - batched).max() < 2e-3                     # fast path == full masked-shift scorer
    assert (gen.argmax(1) == batched.argmax(1)).mean() >= 0.99


def test_logprobs_are_valid(sc, items):
    lp = sc._fast([sc.prefix_ids(INSTR, [], t) for _, t in items])
    assert (lp <= 0).all() and (np.exp(lp).sum(1) <= 1 + 1e-4).all()


def test_gold_label_never_enters_prediction(sc, items):
    # API takes (id, text) only; also changing identical text under different ids yields identical scores
    assert list(inspect.signature(Scorer.score).parameters) == ["self", "instruction", "demos", "items"]
    a = sc.score(INSTR, DEMOS, items[:4]); b = sc.score(INSTR, DEMOS, [("x" + i, t) for i, t in items[:4]])
    assert all(a[i] == b["x" + i] for i, _ in items[:4])


def test_cache_hit_equals_recompute(sc, items):
    sc.cache.clear(); a = sc.score(INSTR, [], items); h0 = sc.stats["cache_hits"]
    b = sc.score(INSTR, [], items)
    assert sc.stats["cache_hits"] - h0 == len(items) and a == b


def test_tie_rule():
    assert Scorer.predict([-1.0, -1.0, -2.0]) == 0 and Scorer.predict([-3, -1, -1]) == 1


def test_metrics_match_hand_example():
    m = macro_metrics([0, 0, 1, 2], [0, 1, 1, 1])
    assert m["accuracy"] == 0.5 and m["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]
    assert abs(m["f1"][0] - 2 / 3) < 1e-9 and m["f1"][2] == 0
