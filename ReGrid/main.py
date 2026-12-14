"""Command-line entry point for the YAML-configured ReGrid workflow."""

import sys
from pathlib import Path

from unitled_helpers import parse_batch_args


if __name__ == "__main__":
    if not parse_batch_args().config:
        sys.argv.extend(("--config", str(Path(__file__).with_name("config.yaml"))))

    from unitled import _unitled_main

    _unitled_main()
