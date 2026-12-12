import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from setfit_repro.data import load_dataset_splits, sample_few_shot  # noqa: E402
from setfit_repro.debug_encoder import HashingEncoder  # noqa: E402
from setfit_repro.metrics import compute_score  # noqa: E402
from setfit_repro.pairs import generate_pairs  # noqa: E402
from setfit_repro.targets import PAPER_AVG_NO_AGNEWS, PAPER_TARGETS, AVG_DATASETS, achievement, status  # noqa: E402
from setfit_repro.trainer import SetFitClassifier, SetFitConfig  # noqa: E402

TEXTS = [f"t{i}" for i in range(16)]
LABELS = [0] * 8 + [1] * 8


def test_pair_count_per_sample():
    pairs = generate_pairs(TEXTS, LABELS, R=20, mode="per_sample")
    assert len(pairs) == 2 * 20 * len(TEXTS)


def test_pair_count_per_class_matches_paper_formula():
    # paper: |T| = 2 * R * |C|
    pairs = generate_pairs(TEXTS, LABELS, R=20, mode="per_class")
    assert len(pairs) == 2 * 20 * 2


@pytest.mark.parametrize("mode", ["per_sample", "per_class"])
def test_pair_labels_are_correct_and_balanced(mode):
    lab = dict(zip(TEXTS, LABELS))
    pairs = generate_pairs(TEXTS, LABELS, R=10, mode=mode)
    for a, b, t in pairs:
        assert (lab[a] == lab[b]) == (t == 1.0)
    assert sum(t for *_, t in pairs) == len(pairs) / 2


def test_positive_pair_never_self_when_possible():
    for a, b, t in generate_pairs(TEXTS, LABELS, R=20):
        if t == 1.0:
            assert a != b


def test_pairs_reproducible_with_seed():
    assert generate_pairs(TEXTS, LABELS, seed=1) == generate_pairs(TEXTS, LABELS, seed=1)
    assert generate_pairs(TEXTS, LABELS, seed=1) != generate_pairs(TEXTS, LABELS, seed=2)


def test_sample_few_shot_balanced_and_seeded():
    tr, _ = load_dataset_splits("synthetic")
    x, y = sample_few_shot(tr.texts, tr.labels, 8, seed=0)
    assert len(x) == 24 and all(y.count(c) == 8 for c in set(y))
    assert (x, y) == sample_few_shot(tr.texts, tr.labels, 8, seed=0)
    assert x != sample_few_shot(tr.texts, tr.labels, 8, seed=1)[0]


def test_mcc_vs_accuracy():
    y = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    p = [0] * 10  # prediksi mayoritas: acc 90%, MCC 0
    assert compute_score("cr", y, p) == pytest.approx(90.0)
    assert compute_score("amazon_cf", y, p) == pytest.approx(0.0)


def test_paper_targets_consistent_with_table2_averages():
    for n in (8, 64):
        avg = np.mean([PAPER_TARGETS[n][d] for d in AVG_DATASETS])
        assert avg == pytest.approx(PAPER_AVG_NO_AGNEWS[n], abs=0.06)


def test_status_thresholds_match_assignment_table():
    # contoh di panduan: paper 92.0 -> ambang 82.8 (90%), tercapai bila >= 87.4 (95%)
    assert status(achievement(87.4, 92.0)) == "Tercapai"
    assert status(achievement(82.8, 92.0)) == "Mendekati"
    assert status(achievement(82.7, 92.0)) == "Belum mencapai ambang"


def test_end_to_end_smoke_learns_and_resets():
    tr, te = load_dataset_splits("synthetic")
    x, y = sample_few_shot(tr.texts, tr.labels, 8, seed=0)
    clf = SetFitClassifier(HashingEncoder(), SetFitConfig(lr=1e-2, seed=0))
    w0 = clf.encoder.emb.weight.detach().clone()
    clf.fit(x, y)
    assert not np.allclose(w0.numpy(), clf.encoder.emb.weight.detach().numpy())  # body ikut ter-fine-tune
    assert clf.last_train_info["loss_last"] < clf.last_train_info["loss_first"]
    acc = compute_score("synthetic", te.labels, clf.predict(te.texts))
    assert acc > 70
    clf.reset()  # bobot kembali ke checkpoint awal -> split berikutnya independen
    assert np.allclose(w0.numpy(), clf.encoder.emb.weight.detach().numpy())


def test_hf_encoder_path_with_local_tiny_bert(tmp_path):
    """Menguji HFSentenceEncoder (mean pooling, tokenisasi, fine-tuning) dengan BERT mini lokal."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(
        {w for t in load_dataset_splits("synthetic")[0].texts for w in t.split()}
    )
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=64)
    BertModel(cfg).save_pretrained(tmp_path)

    from setfit_repro.encoder import HFSentenceEncoder

    enc = HFSentenceEncoder(str(tmp_path), max_length=16)
    e = enc.encode(["good movie", "bad movie is it", "good movie"])
    assert e.shape == (3, 32) and np.allclose(e[0], e[2], atol=1e-5)  # urutan asli terjaga, deterministik
    tr, te = load_dataset_splits("synthetic")
    x, y = sample_few_shot(tr.texts, tr.labels, 8, seed=0)
    clf = SetFitClassifier(enc, SetFitConfig(lr=5e-4, seed=0, R=5)).fit(x, y)
    assert clf.last_train_info["n_pairs"] == 2 * 5 * 24
    assert compute_score("synthetic", te.labels, clf.predict(te.texts)) > 50
