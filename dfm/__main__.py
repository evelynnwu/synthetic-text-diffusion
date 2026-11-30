"""CLI entry point and portable deadline for pool generation."""

import argparse
import math
import subprocess
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["generate"]:
        parser = argparse.ArgumentParser(prog="python -m dfm generate", add_help=False, allow_abbrev=False)
        parser.add_argument("--wall-seconds", type=float)
        deadline, options = parser.parse_known_args(argv[1:])
        if deadline.wall_seconds is not None and not {"-h", "--help"}.intersection(options):
            if not math.isfinite(deadline.wall_seconds) or deadline.wall_seconds <= 0:
                parser.error("--wall-seconds must be finite and positive.")
            worker = subprocess.Popen([
                sys.executable, "-m", "dfm", "generate", "--checkpoint-every", "1", *options,
            ])
            try:
                return worker.wait(timeout=deadline.wall_seconds)
            except subprocess.TimeoutExpired:
                worker.kill()
                try:
                    worker.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
                print("Generation reached its deadline. Rerun to resume from the last checkpoint.", file=sys.stderr)
                return 124

    from dfm.baseline import main as run

    run(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
