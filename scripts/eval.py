import argparse
from pathlib import Path


def run_part(part, args):
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)

    if part == "mae":
        from part_a_mae.eval import eval_mae
        eval_mae(
            mae_ckpt=str(ckpt_dir / "mae.pt"),
            clf_ckpt=str(ckpt_dir / "mae_clf.pt"),
            results_dir=str(Path(args.results_dir) / "mae"),
            seed=args.seed,
        )

    elif part == "vae":
        from part_b_vae.eval import eval_vae
        eval_vae(
            uhat_root=str(data_dir / "uhat"),
            ckpt_path=str(ckpt_dir / "vae.pt"),
            results_dir=args.results_dir,
            seed=args.seed,
        )

    elif part == "diffusion":
        from part_c_diffusion.eval import eval_diffusion
        eval_diffusion(
            uhat_root=str(data_dir / "uhat"),
            ckpt_path=str(ckpt_dir / "diffusion.pt"),
            results_dir=args.results_dir,
            seed=args.seed,
        )

    elif part == "rag":
        from part_d_rag.eval import eval_rag

        eval_rag(
            index_dir=str(ckpt_dir / "rag_index"),
            results_dir=str(Path(args.results_dir) / "rag"),
            seed=args.seed,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified evaluation & figure generation CLI.")
    parser.add_argument(
        "--part",
        required=True,
        choices=["mae", "vae", "diffusion", "rag", "all"],
        help="Which part to evaluate.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data directory.")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints", help="Checkpoint directory.")
    parser.add_argument("--results-dir", type=str, default="results", help="Results output directory.")
    return parser.parse_args()


def main():
    args = parse_args()
    parts = ["mae", "vae", "diffusion", "rag"] if args.part == "all" else [args.part]
    for part in parts:
        print(f"\n=== Evaluating: {part.upper()} ===")
        run_part(part, args)


if __name__ == "__main__":
    main()
