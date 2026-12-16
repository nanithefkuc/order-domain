#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

cmd="${1:-run}"
shift || true

single_host_runs() {
    export CARGO_PROFILE_TEST_OPT_LEVEL=0
    local run=(cargo llvm-cov nextest --no-report --no-tests=warn)
    cargo llvm-cov clean --profraw-only
    "${run[@]}" --all-features
    local tier
    for tier in ${TIERS}; do
        echo "── SIMD_BACKEND=${tier}"
        SIMD_BACKEND="${tier}" "${run[@]}" --all-features
    done
    "${run[@]}" --no-default-features
}

cov_ignore() {
    if [[ -n "${COV_IGNORE}" ]]; then
        printf '%s\n' --ignore-filename-regex "${COV_IGNORE}"
    fi
}

case "${cmd}" in
    run)
        single_host_runs
        mapfile -t ignore < <(cov_ignore)
        cargo llvm-cov report --summary-only --fail-under-lines "${COV_MIN}" "${ignore[@]}"
        ;;
    html)
        single_host_runs
        mapfile -t ignore < <(cov_ignore)
        cargo llvm-cov report --html "${ignore[@]}"
        echo "target/llvm-cov/html/index.html"
        ;;
    shard)
        shard="${1:?usage: coverage.sh shard <SHARD>}"
        emulated=(${COV_EMULATED_TIERS})
        if [[ "${shard}" != native ]]; then
            valid=
            for tier in "${emulated[@]}"; do
                [[ "${shard}" == "${tier}" ]] && valid=1
            done
            if [[ -z "${valid}" ]]; then
                printf 'cover-shard: unknown shard %s\n' "${shard}" >&2
                exit 2
            fi
        fi
        export CARGO_LLVM_COV_TARGET_DIR="${PWD}/target/llvm-cov-target"
        export CARGO_PROFILE_TEST_OPT_LEVEL=0
        run=(cargo llvm-cov nextest --remap-path-prefix --no-report --no-tests=fail)
        forced() {
            echo "── SIMD_BACKEND=${1} (tier-execution enforced)"
            SIMD_BACKEND="${1}" ORDER_DOMAIN_REQUIRE_TIER="${1}" "${run[@]}" --all-features
        }
        cargo llvm-cov clean --workspace
        if [[ "${shard}" == native ]]; then
            "${run[@]}" --all-features
            for tier in ${TIERS}; do
                skip=
                for entry in "${emulated[@]}"; do
                    [[ "${tier}" == "${entry}" ]] && skip=1
                done
                [[ -n "${skip}" ]] || forced "${tier}"
            done
            "${run[@]}" --no-default-features
        else
            forced "${shard}"
        fi
        out="coverage-${shard}"
        rm -rf "${out}"
        mkdir -p "${out}"
        cp "${CARGO_LLVM_COV_TARGET_DIR}"/*.profraw "${out}"/
        "$0" identity "${shard}" >"${out}/identity"
        ;;
    merge)
        export CARGO_PROFILE_TEST_OPT_LEVEL=0
        export CARGO_LLVM_COV_TARGET_DIR="${PWD}/target/llvm-cov-target"
        want=(native ${COV_EMULATED_TIERS})
        expected=$(printf 'coverage-%s\n' "${want[@]}" | sort)
        present=$(find . -maxdepth 1 -type d -name 'coverage-*' -printf '%f\n' | sort)
        if [[ "${present}" != "${expected}" ]]; then
            printf 'cover-merge: expected shard directories:\n%s\nfound:\n%s\n' \
                "${expected}" "${present:-<none>}" >&2
            exit 1
        fi
        for shard in "${want[@]}"; do
            dir="coverage-${shard}"
            if ! "$0" identity "${shard}" | diff -u "${dir}/identity" -; then
                printf 'cover-merge: identity mismatch for shard %s\n' "${shard}" >&2
                exit 1
            fi
            found=
            for file in "${dir}"/*.profraw; do
                if [[ -f "${file}" && -s "${file}" ]]; then
                    found=1
                fi
            done
            if [[ -z "${found}" ]]; then
                printf 'cover-merge: shard %s carries no non-empty .profraw file\n' "${shard}" >&2
                exit 1
            fi
        done
        build=(cargo llvm-cov nextest --remap-path-prefix --no-report --no-tests=pass -E 'none()')
        cargo llvm-cov clean --workspace
        "${build[@]}" --all-features
        "${build[@]}" --no-default-features
        for shard in "${want[@]}"; do
            dir="coverage-${shard}"
            for file in "${dir}"/*.profraw; do
                if [[ -f "${file}" && -s "${file}" ]]; then
                    cp "${file}" "${CARGO_LLVM_COV_TARGET_DIR}/${shard}-$(basename "${file}")"
                fi
            done
        done
        mapfile -t ignore < <(cov_ignore)
        cargo llvm-cov report --remap-path-prefix --summary-only --fail-under-lines "${COV_MIN}" "${ignore[@]}"
        ;;
    identity)
        shard="${1:?usage: coverage.sh identity <SHARD>}"
        dirty=$(git status --porcelain --untracked-files=no)
        if [[ -n "${dirty}" ]]; then
            printf 'cover-identity: refusing to record an identity for uncommitted tracked changes\n' >&2
            exit 1
        fi
        tree=$(git rev-parse 'HEAD^{tree}')
        printf 'shard %s\ntree %s\n' "${shard}" "${tree}"
        rustc -vV
        cargo llvm-cov --version
        cargo nextest --version | sed -n 1p
        printf 'rustflags %s\n' "${RUSTFLAGS:-}"
        ;;
    *)
        printf 'coverage.sh: unknown command "%s"\n' "${cmd}" >&2
        exit 2
        ;;
esac
