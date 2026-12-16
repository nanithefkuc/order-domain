#!/usr/bin/env bash
# Cargo target runner for the emulated hosted coverage shards. Hosted x86-64
# runners differ in CPU generation, and `SIMD_BACKEND` only downgrades, so the
# GFNI shard runs every test process under Intel SDE emulating Sapphire Rapids.
# CI installs this runner only for that shard.
set -euo pipefail
exec "${SDE_PATH:?SDE_PATH must name the SDE install directory}/sde64" -spr -- "$@"
