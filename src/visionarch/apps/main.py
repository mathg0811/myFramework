"""Commands of the target architecture (docs/ARCHITECTURE.md §3).

    visionarch-next build <config>            continue building a model
    visionarch-next build approve <config>    release it; only a person runs this
    visionarch-next run <config>              run a model on a source
    visionarch-next serve <config>            run a model behind HTTP
    visionarch-next ingest <config>           take in recordings
    visionarch-next evaluate <config>         accuracy of an existing model
    visionarch-next bench <config> --out F    latency of an existing model

Exit codes: 0 success, 1 failure while working, 2 invalid input, 3 the model was rejected.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence

from visionarch.shared.errors import InvalidInputError, VisionArchError


def _parse(arguments: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="visionarch-next")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "ingest", "evaluate"):
        commands.add_parser(name).add_argument("config")
    build = commands.add_parser("build")
    build.add_argument("words", nargs="+", metavar="[approve] config")
    serve = commands.add_parser("serve")
    serve.add_argument("config")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    bench = commands.add_parser("bench")
    bench.add_argument("config")
    bench.add_argument("--warmup", type=int, default=20)
    bench.add_argument("--repeats", type=int, default=200)
    bench.add_argument("--out", required=True)
    options = parser.parse_args(arguments)
    if options.command == "build":
        *before, options.config = options.words
        if before not in ([], ["approve"]):
            parser.error("usage: visionarch-next build [approve] config")
        options.approved = bool(before)
    return options


# Each command imports its libraries itself: running a model must not need the training extra.
def _build(options: argparse.Namespace) -> object:
    from visionarch.apps.lifecycle.main import main as command

    return command(options.config, options.approved)


def _run(options: argparse.Namespace) -> object:
    from visionarch.apps.run.main import main as command

    return command(options.config)


def _serve(options: argparse.Namespace) -> object:
    from visionarch.apps.serve.main import main as command

    command(options.config, options.host, options.port)
    return None


def _ingest(options: argparse.Namespace) -> object:
    from visionarch.apps.ingest.main import main as command

    return command(options.config)


def _evaluate(options: argparse.Namespace) -> object:
    from visionarch.apps.measure.main import accuracy

    return accuracy(options.config)


def _bench(options: argparse.Namespace) -> object:
    from visionarch.apps.measure.main import latency

    return latency(options.config, options.warmup, options.repeats, options.out)


COMMANDS: dict[str, Callable[[argparse.Namespace], object]] = {
    "build": _build,
    "run": _run,
    "serve": _serve,
    "ingest": _ingest,
    "evaluate": _evaluate,
    "bench": _bench,
}


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one command and print its result as JSON."""
    options = _parse(arguments)
    try:
        result = COMMANDS[options.command](options)
    except VisionArchError as error:
        sys.stderr.write(f"{type(error).__name__}: {error}\n")
        return 2 if isinstance(error, InvalidInputError) else 1
    if result is not None:
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
    rejected = isinstance(result, dict) and result.get("stage") == "rejected"
    return 3 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
