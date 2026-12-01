#!/usr/bin/env bash
# Whole diagnostic, in order. Needs the reference project next to this one, with its `long`
# dataset and feature analysis built and the XEMA history downloaded (see README).
set -euo pipefail
cd "$(dirname "$0")/.."

uv run llobregat-diag build
uv run llobregat-diag episodes
uv run llobregat-diag run
uv run llobregat-diag evaluate
uv run llobregat-diag figures
