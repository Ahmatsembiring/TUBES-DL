"""Jalankan eksperimen few-shot SetFit: dataset x N-per-kelas x 10 split. Hasil ditulis ke JSONL (bisa di-resume).

Contoh (Colab/Kaggle GPU):
    python scripts/run_experiment.py --datasets cr --n-shots 8 --seeds 0-9 --tag baseline
    python scripts/run_experiment.py --datasets all --n-shots 8 64 --tag baseline --amp
Smoke test tanpa internet/GPU:
    python scripts/run_experiment.py --datasets synthetic --model hashing-debug --n-shots 8 --seeds 0-2 --tag smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from setfit_repro.data import DATASETS, load_dataset_splits, sample_few_shot  # noqa: E402
from setfit_repro.metrics import compute_score  # noqa: E402
from setfit_repro.trainer import SetFitClassifier, SetFitConfig  # noqa: E402

MODELS = {
    "mpnet": "sentence-transformers/paraphrase-mpnet-base-v2",       # SetFit-MPNet (110M) - model utama
    "roberta": "sentence-transformers/all-roberta-large-v1",         # SetFit-RoBERTa (355M)
    "minilm": "sentence-transformers/paraphrase-MiniLM-L3-v2",       # SetFit-MiniLM (15M)
}

    
def parse_seeds(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cr"], help="nama dataset atau 'all'")
    ap.add_argument("--n-shots", nargs="+", type=int, default=[8])
    ap.add_argument("--seeds", default="0-9", help="contoh: 0-9 atau 0,1,2")
    ap.add_argument("--model", default="mpnet", help="mpnet|roberta|minilm|hashing-debug|<nama HF>")
    ap.add_argument("--R", type=int, default=20)
    ap.add_argument("--pair-mode", default="per_sample", choices=["per_sample", "per_class"])
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--head-C", type=float, default=1.0, help="kebalikan regularisasi L2 head (kecil = kuat)")
    ap.add_argument("--l2-normalize", action="store_true", help="normalisasi L2 embedding sebelum head")
    ap.add_argument("--amp", action="store_true", help="mixed precision fp16 (GPU)")
    ap.add_argument("--max-test", type=int, default=None, help="batasi ukuran test set (hanya untuk debug cepat)")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--out", default=None, help="default: results/<tag>.jsonl")
    args = ap.parse_args()

    names = list(DATASETS) if args.datasets == ["all"] else args.datasets
    seeds = parse_seeds(args.seeds)
    out = Path(args.out or f"results/{args.tag}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["dataset"], r["n"], r["seed"]))

    # encoder dimuat sekali; bobot awal dipulihkan sebelum tiap split
    if args.model == "hashing-debug":
        from setfit_repro.debug_encoder import HashingEncoder

        encoder = HashingEncoder()
    else:
        from setfit_repro.encoder import HFSentenceEncoder

        encoder = HFSentenceEncoder(MODELS.get(args.model, args.model), max_length=args.max_length, amp=args.amp)

    cfg = SetFitConfig(R=args.R, pair_mode=args.pair_mode, batch_size=args.batch_size,
                       epochs=args.epochs, lr=args.lr, head_C=args.head_C, l2_normalize=args.l2_normalize)

    clf = SetFitClassifier(encoder, cfg)

    for name in names:
        train, test = load_dataset_splits(name, max_test=args.max_test)
        for n in args.n_shots:
            for seed in seeds:
                if (name, n, seed) in done:
                    continue
                x, y = sample_few_shot(train.texts, train.labels, n, seed)
                clf.cfg.seed = seed
                t0 = time.time()
                clf.fit(x, y)
                pred = clf.predict(test.texts)
                score = compute_score(name, test.labels, pred)
                rec = {"dataset": name, "n": n, "seed": seed, "score": score,
                       "train_seconds": time.time() - t0, "model": args.model, "tag": args.tag,
                       "cfg": cfg.to_dict(), **clf.last_train_info}
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[{name} N={n} seed={seed}] score={score:.2f} "
                      f"pairs={rec['n_pairs']} loss {rec['loss_first']:.3f}->{rec['loss_last']:.3f} "
                      f"({rec['train_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
