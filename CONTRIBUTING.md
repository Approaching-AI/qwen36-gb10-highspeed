[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING.zh-CN.md)

# Contributing

## Share a reproduction result

After a formal immutable release tag is published, run both formal profiles.
Open the [reproduction Issue template](.github/ISSUE_TEMPLATE/reproduction.yml)
and create one reproduction Issue per profile and attach only that profile
run's manually reviewed `report.md`, `environment.json`, and `summary.json`.

## Report a runtime problem

Include the release, profile, exact command, expected outcome, actual outcome,
and the smallest sanitized log excerpt that demonstrates the failure.

## Propose a runtime or profile change

Explain the model precision, target hardware, changed arguments or sources,
correctness evidence, and a same-workload before/after benchmark. Runtime or
profile changes require a new release and recertification.

## Run the CPU-only checks

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall -q src tools benchmark
.venv/bin/python tools/scan_public_tree.py --root .
git diff --check
```

## Security and privacy

Never upload model weights, `.part` files, full server logs, credentials,
tokens, private network values, usernames, hostnames, absolute paths, shell
history, or unreviewed environment dumps. Report security issues through
[SECURITY.md](SECURITY.md), not a public Issue.
