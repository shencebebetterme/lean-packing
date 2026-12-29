# Local validation

Run `./scripts/check.sh` after changes. For the reference capture, use the
documented isolated Python environment and run
`PYTHON=.venv/bin/python ./scripts/check.sh --framework`. Stage only relevant
files and commit and push after local validation. Keep GitHub Actions manual
only with `workflow_dispatch` and start a run only on explicit request.
