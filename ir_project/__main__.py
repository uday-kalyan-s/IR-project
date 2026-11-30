import argparse
from pathlib import Path

from .data import GOLD
from .workflow import OPTIONAL_PROJECTS, PROJECTS, TRAINED_PROJECTS, develop, predict


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scientific claim source retrieval for CheckThat! Task 4b")
    modes = parser.add_subparsers(dest="mode", required=True)
    dev = modes.add_parser("dev", help="select methods and settings with development MRR")
    test = modes.add_parser("predict", help="rank the test tweets using the frozen development configuration")
    full = modes.add_parser("full", help="run dev, predict test, and score using the official data")
    smoke = modes.add_parser("smoke", help="verify the same workflow on a small synthetic dataset")
    for mode in (dev, test, full):
        mode.add_argument("--data-dir", type=Path, default=Path("data"))
        mode.add_argument("--output-dir", type=Path, default=Path("runs"))
        mode.add_argument("--device", help="local PyTorch device for neural retrieval, such as cuda or cpu")
        mode.add_argument("--batch-size", type=int, default=32, help="neural inference batch size")
    for mode in (dev, full, smoke):
        mode.add_argument("--project", choices=["all", *PROJECTS], default="all")
    for mode in (dev, full):
        mode.add_argument("--profile", choices=["cpu", "neural"], default="cpu", help="quantity evidence profile")
        mode.add_argument("--with-coil", action="store_true", help="include COIL when running all projects")
        mode.add_argument("--with-deep-retrieval", action="store_true", help="include Deep Retrieval when running all projects")
        mode.add_argument("--with-learned-sparse", action="store_true", help="include SPLADE when running all projects")
        mode.add_argument("--deep-profile", choices=["small", "paper"], default="small",
                          help="Deep Retrieval models: small fits a 6 GB GPU, paper follows the publication")
    full.add_argument("--skip-download", action="store_true", help="use the official files already in --data-dir")
    full.add_argument("--readme", type=Path, help="fill the README results section after final scoring")
    smoke.add_argument("--output-dir", type=Path, default=Path("smoke_runs"))
    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size must be positive")
    if getattr(args, "profile", "cpu") == "neural" and args.project not in {"all", "quantity-evidence"}:
        parser.error("--profile neural requires quantity-evidence or all projects")
    return args


def main() -> None:
    args = arguments()
    try:
        if args.mode == "predict":
            predict(args.data_dir, args.output_dir, args.device, args.batch_size)
            return

        if args.project == "all":
            requested = {
                "coil": getattr(args, "with_coil", False),
                "deep-retrieval": getattr(args, "with_deep_retrieval", False),
                "learned-sparse": getattr(args, "with_learned_sparse", False),
            }
            projects = [name for name in PROJECTS if name not in OPTIONAL_PROJECTS or requested[name]]
        else:
            projects = [args.project]
        if args.mode == "dev":
            develop(
                args.data_dir, args.output_dir, projects, args.profile, args.device, args.batch_size,
                deep_profile=args.deep_profile,
            )
            return

        from evaluate_4b import score_run

        if args.mode == "smoke":
            from .smoke_data import make_fixture

            data_dir = args.output_dir / "fixture"
            make_fixture(data_dir)
            develop(data_dir, args.output_dir, projects, "cpu", None, 32, dataset="synthetic")
            predict(data_dir, args.output_dir, None, 32)
            score_run(data_dir / GOLD, args.output_dir)
            return

        from fetch_data import fetch_stage

        if not args.skip_download:
            fetch_stage("dev", args.data_dir, include_train=bool(TRAINED_PROJECTS.intersection(projects)))
        develop(
            args.data_dir, args.output_dir, projects, args.profile, args.device, args.batch_size,
            deep_profile=args.deep_profile,
        )
        if not args.skip_download:
            fetch_stage("test", args.data_dir)
        predict(args.data_dir, args.output_dir, args.device, args.batch_size)
        if not args.skip_download:
            fetch_stage("score", args.data_dir)
        score_run(args.data_dir / GOLD, args.output_dir, args.readme)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
