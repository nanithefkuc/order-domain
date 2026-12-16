#!/usr/bin/env bash
# Shared configuration constants for the order-domain tooling scripts.

CRATE="order-domain"
MSRV="1.93"

# Backend tiers exercised per process, strongest first.
case "$(uname -m)" in
    x86_64 | i686 | i386) TIERS="v3_gfni_crypto v3 v2 scalar" ;;
    *) TIERS="scalar" ;;
esac

# Minimum line coverage, enforced in CI.
COV_MIN="95"

# Runtime dependency allowlist (U5). Dev dependencies are not checked: the
# benchmark harness, property testing, and competitor baselines are dev-only.
EXTERNAL="archmage rayon"
ECOSYSTEM="simdispatch fgf butterfly-fft poly-ring polymat gfm structmat fgraph softmetric lattica ratematch order-domain funcfield linear-code key-equation-engine gs-engine fengrao-engine reliability-engine bp-engine lattice-engine sc-engine ag-codes contort multiplicity alternant reed-muller streaming-rs mix-dpc ccrlnc raptor-q ldpc polar latticode gldlc"

# Stable API tool pins; these match api/metadata.txt and the CI api job.
API_NIGHTLY="nightly-2026-09-30"
API_PUBLIC_API="0.52.0"
API_FORMAT="61"
API_TARGETS="x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu wasm32-unknown-unknown"
API_PATHS_MODE="enforce"
# Every Cargo feature except default and internals; api.sh fails when this
# disagrees with the manifest, so a new feature cannot drop out of the all cell.
API_STABLE_FEATURES="simd,simd512,std"

# Coverage: the library forbids unsafe and every line counts; no exclusions.
COV_IGNORE=""
# Tiers CI runs under Intel SDE in their own shard so the strongest tier
# executes whatever CPU the runner picked up; the native shard runs the rest.
COV_EMULATED_TIERS="v3_gfni_crypto"

# This crate owns no library unsafe (#![forbid(unsafe_code)]); no Miri targets.
MIRI=""

# Resolve pinned benchmark core: prefer ETALE_CORE, fall back to legacy
# FEC_GOLDEN_CORE. Benchmarks run under etale-bench on a compute node.
resolve_bench_core() {
    local core="${ETALE_CORE:-${FEC_GOLDEN_CORE:-}}"
    if [[ -z "${core}" ]]; then
        echo "error: ETALE_CORE is not set (run benchmarks under etale-bench on a compute node)" >&2
        return 1
    fi
    export ETALE_CORE="${core}"
    export FEC_GOLDEN_CORE="${core}"
    printf '%s\n' "${core}"
}
