# Standalone `order-domain` tooling. Run `just --list` for the public surface.
# Heavy multi-step logic lives in `scripts/`; normal `cargo` commands are fine
# for fast inner-loop work.

set shell := ["bash", "-uc"]
set positional-arguments

_default:
    @just --list --unsorted

# Verify required tools and toolchains are installed on this node.
doctor:
    @scripts/checks.sh doctor

# Run tests on the host's best backend, `just test tiers`, or `just test tiers-strict`.
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    source scripts/common.sh
    has_nextest=0
    command -v cargo-nextest >/dev/null 2>&1 && has_nextest=1
    if [[ "${1:-}" == "tiers" ]]; then
        shift
        if [[ $# -eq 0 ]] && [[ "${has_nextest}" == 1 ]]; then
            cargo nextest run --all-features
            for tier in ${TIERS}; do
                echo "── SIMD_BACKEND=${tier}"
                SIMD_BACKEND="${tier}" cargo nextest run --all-features
            done
            cargo test --doc --all-features
        elif [[ "$*" == *"--test"* || "$*" == *"--lib"* || "$*" == *"--doc"* ]]; then
            cargo test --all-features "$@"
            for tier in ${TIERS}; do
                echo "── SIMD_BACKEND=${tier}"
                SIMD_BACKEND="${tier}" cargo test --all-features "$@"
            done
        else
            cargo test --all-features --lib --tests "$@"
            for tier in ${TIERS}; do
                echo "── SIMD_BACKEND=${tier}"
                SIMD_BACKEND="${tier}" cargo test --all-features --lib --tests "$@"
            done
            cargo test --doc --all-features "$@"
        fi
    elif [[ "${1:-}" == "tiers-strict" ]]; then
        shift
        if [[ $# -eq 0 ]] && [[ "${has_nextest}" == 1 ]]; then
            for tier in ${TIERS}; do
                echo "── SIMD_BACKEND=${tier} (strict)"
                SIMD_BACKEND="${tier}" ORDER_DOMAIN_REQUIRE_TIER="${tier}" \
                    cargo nextest run --all-features
            done
        elif [[ $# -eq 0 ]]; then
            for tier in ${TIERS}; do
                echo "── SIMD_BACKEND=${tier} (strict)"
                SIMD_BACKEND="${tier}" ORDER_DOMAIN_REQUIRE_TIER="${tier}" \
                    cargo test --all-features --lib --tests
            done
        else
            for tier in ${TIERS}; do
                echo "── SIMD_BACKEND=${tier} (strict)"
                SIMD_BACKEND="${tier}" ORDER_DOMAIN_REQUIRE_TIER="${tier}" \
                    cargo test --all-features "$@"
            done
        fi
    elif [[ $# -eq 0 ]] && [[ "${has_nextest}" == 1 ]]; then
        cargo nextest run --all-features
        cargo test --doc --all-features
    else
        cargo test --all-features "$@"
    fi

# Run the PR validation gate (`all`), or one check (lint, doc, doc-stable, deps, features, miri, coverage, coverage-html, api, msrv, cross, package, publish-dry, release).
validate CHECK="all" *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{CHECK}}" in
        all)
            just validate lint
            just validate deps
            just validate doc
            cargo test
            cargo test --doc --no-default-features
            cargo test --doc --all-features
            just validate coverage
            echo "order-domain: validated"
            ;;
        lint)
            cargo fmt --all --check
            cargo clippy --all-targets --no-default-features -- -D warnings
            cargo clippy --all-targets --no-default-features --features std -- -D warnings
            cargo clippy --all-targets -- -D warnings
            cargo clippy --all-targets --features simd512 -- -D warnings
            cargo clippy --all-targets --all-features -- -D warnings
            ;;
        doc)
            RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
            ;;
        doc-stable)
            RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
            ;;
        deps)
            scripts/checks.sh deps
            ;;
        features)
            if command -v cargo-nextest >/dev/null 2>&1; then
                for flags in \
                    "--no-default-features" \
                    "--no-default-features --features std" \
                    "" \
                    "--features simd512" \
                    "--all-features"
                do
                    # shellcheck disable=SC2086
                    cargo nextest run $flags
                done
            else
                cargo test --lib --tests --no-default-features
                cargo test --lib --tests --no-default-features --features std
                cargo test --lib --tests
                cargo test --lib --tests --features simd512
                cargo test --lib --tests --all-features
            fi
            cargo test --doc --no-default-features
            cargo test --doc
            cargo test --doc --all-features
            ;;
        miri)
            scripts/checks.sh miri
            ;;
        coverage)
            scripts/coverage.sh run
            ;;
        coverage-html)
            scripts/coverage.sh html
            ;;
        api)
            scripts/api.sh check
            ;;
        msrv)
            scripts/checks.sh msrv
            ;;
        cross)
            cargo build --lib --target aarch64-unknown-linux-gnu --no-default-features
            cargo build --lib --target wasm32-unknown-unknown --no-default-features
            ;;
        package)
            scripts/checks.sh package
            ;;
        publish-dry)
            scripts/checks.sh publish --dry-run
            ;;
        release)
            just validate all
            just validate miri
            just validate features
            just validate msrv
            just validate cross
            just validate doc-stable
            just validate package
            just validate api
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            printf 'valid checks: all lint doc doc-stable deps features miri coverage coverage-html api msrv cross package publish-dry release\n' >&2
            exit 2
            ;;
    esac

# Run crate benchmarks (run `just bench help` for modes; use under `etale-bench`).
bench MODE="help" *ARGS:
    @scripts/bench.sh "{{MODE}}" {{ARGS}}

# Rewrite the committed api/ inventory (run only inside an authorized API change).
api-update:
    @scripts/api.sh update

# Advisory audit of open release-target Issues and PRs before cutting a release (U9).
release-preflight VERSION BASE="":
    @scripts/release-preflight.sh "{{VERSION}}" "{{BASE}}"

# ── Private CI helpers (hidden from `just --list`) ───────────────────────────

[private]
_cover-shard SHARD:
    @scripts/coverage.sh shard "{{SHARD}}"

[private]
_cover-merge:
    @scripts/coverage.sh merge
