# Contributing

CastleArq is maintained independently as time permits. Releases are made when evidence and maintenance capacity justify them. There is no release schedule or service-level agreement.

Use Linux and an isolated Python environment. Install development dependencies with `python -m pip install ".[dev]"` and run `python -m pytest` from the repository root. The ordinary suite uses no model download or specialized GPU. Native OpenVINO integration tests are separate opt-in checks.

For a defect, provide the Core version or commit, distribution hash, OS and Python versions, backend and runtime build, minimal reproduction, expected result and observed exit code or HTTP error. Share relevant logs with credentials, local paths and conversations removed.

Keep pull requests small and tied to an observed problem. Preserve model identity, admission and CLI/HTTP contracts. Include relevant tests or reproducible checks and update the documentation when behavior changes. External contributions are reviewed as time permits. Experimental work and requests outside the documented profiles may be deferred.
