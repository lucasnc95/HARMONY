#!/usr/bin/env bash
# Convenience wrapper for the Colab session audit (issue #36).
# The implementation is pure-stdlib Python so it is callable from a Colab cell
# and from this shell entrypoint without a PyTorch/CUDA dependency.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${script_dir}/session_audit.py" "$@"
