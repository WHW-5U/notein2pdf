import argparse
import os
import sys

from .converter import convert_backup_zip, convert_single_in_file


def main():
    parser = argparse.ArgumentParser(
        prog="notein2pdf",
        description="Convert Notein (.in) notes or full backup (.zip) archives to vector PDFs.",
    )
    parser.add_argument(
        "input",
        help="Path to a single .in file or a full Notein backup .zip archive.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output PDF file path (for .in input) or output directory (for .zip input).",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=max(2, min(6, os.cpu_count() or 4)),
        help="Number of parallel CPU workers for batch .zip conversion (default: 4-6).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.35,
        help="Stylus pressure curve gamma (higher = thinner light strokes, default: 1.35).",
    )
    parser.add_argument(
        "--skip-trash",
        action="store_true",
        help="Skip notes in the Notein trash bin when converting a .zip backup.",
    )
    args = parser.parse_args()

    inp = args.input
    if not os.path.exists(inp):
        print(f"Error: input path not found: {inp}", file=sys.stderr)
        sys.exit(1)

    lower = inp.lower()
    if lower.endswith(".in"):
        out_path = args.output
        if os.path.isdir(out_path) or out_path.endswith(os.sep):
            base = os.path.splitext(os.path.basename(inp))[0] + ".pdf"
            out_path = os.path.join(out_path, base)
        npg, status = convert_single_in_file(inp, out_path, pressure_gamma=args.gamma)
        print(f"{status}: {out_path} ({npg} pages)")
        sys.exit(0 if status == "OK" else 1)
    elif lower.endswith(".zip"):
        summary = convert_backup_zip(
            inp,
            args.output,
            workers=args.workers,
            pressure_gamma=args.gamma,
            include_trash=not args.skip_trash,
        )
        print(
            f"Done! OK={summary['ok']}/{summary['total']}, "
            f"Pages={summary['pages']}, Errors={summary['errors']}, "
            f"Time={summary['elapsed']}s"
        )
        print(f"Report: {summary['report']}")
        sys.exit(0 if summary["errors"] == 0 else 1)
    else:
        print("Error: input must be a .in file or a .zip backup archive.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
