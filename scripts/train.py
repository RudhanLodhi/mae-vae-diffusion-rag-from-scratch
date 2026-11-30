import argparse
from pathlib import Path


def _filter_none(kwargs):
    """drop None values so each part falls back to its own default hyperparameters
    """
    return {k: v for k, v in kwargs.items() if v is not None}


def run_part(part, args):
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)

    common_train = _filter_none({
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "results_dir": args.results_dir,
    })

    if part == "mae":
        from part_a_mae.train import train_mae
        from part_a_mae.classifier import train_classifier
        mae_ckpt = str(ckpt_dir / "mae.pt")
        mae_res = str(Path(args.results_dir) / "mae")
        mae_train_kwargs = {**common_train, "results_dir": mae_res}
        train_mae(ckpt_path=mae_ckpt, **mae_train_kwargs)
        train_classifier(
            mae_ckpt=mae_ckpt,
            clf_ckpt=str(ckpt_dir / "mae_clf.pt"),
            results_dir=mae_res,
            seed=args.seed,
        )

    elif part == "vae":
        from part_b_vae.train import train_vae
        train_vae(
            uhat_root=str(data_dir / "uhat"),
            ckpt_path=str(ckpt_dir / "vae.pt"),
            **common_train,
        )

    elif part == "diffusion":
        from part_c_diffusion.train import train_diffusion
        train_diffusion(
            uhat_root=str(data_dir / "uhat"),
            ckpt_path=str(ckpt_dir / "diffusion.pt"),
            **common_train,
        )

    elif part == "rag":
        from part_d_rag.build_index import build_index

        build_index(
            index_dir=str(ckpt_dir / "rag_index"),
            **_filter_none({"batch_size": args.batch_size}),
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Unified training / index-building CLI.")
    parser.add_argument(
        "--part",
        required=True,
        choices=["mae", "vae", "diffusion", "rag", "all"],
        help="Which part to train (or 'rag' to build the embedding index).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override default epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override default batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override default learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory.")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints", help="Checkpoint directory.")
    parser.add_argument("--results-dir", type=str, default="results", help="Results output directory.")
    return parser.parse_args()


def main():
    args = parse_args()
    parts = ["mae", "vae", "diffusion", "rag"] if args.part == "all" else [args.part]
    for part in parts:
        print(f"\n=== Training: {part.upper()} ===")
        run_part(part, args)


if __name__ == "__main__":
    main()
