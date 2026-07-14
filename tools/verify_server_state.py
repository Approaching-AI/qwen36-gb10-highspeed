#!/usr/bin/env python3
from __future__ import annotations

import argparse

from qwen36_repro.server_state import ServerStateError, verify_server


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=("cache-on", "cache-off"))
    parser.add_argument(
        "--health-url",
        default="http://127.0.0.1:30000/health",
    )
    args = parser.parse_args()
    try:
        verify_server(args.profile, args.health_url)
    except ServerStateError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
