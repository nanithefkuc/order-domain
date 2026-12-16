#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

mode="${1:-help}"
shift || true

case "${mode}" in
    help|-h|--help)
        cat <<'EOF'
Usage: just bench <mode> [args...]

Modes:
  save [name] [args...]       Save a Criterion baseline (`before`) for a bench target
  compare [name] [args...]    Compare against the saved Criterion baseline (`before`)

Bench targets: `order_domain`. Benchmarks must run under etale-bench on a compute
node, pinned to ETALE_CORE, and never across sessions. See BENCHMARKS.md.
EOF
        ;;
    save|compare)
        core=$(resolve_bench_core)
        name="${1:-}"
        shift || true
        select=()
        [[ -n "${name}" ]] && select=(--bench "${name}")
        flag=$([[ "${mode}" == save ]] && echo "--save-baseline" || echo "--baseline")
        echo "pinned to core ${core}"
        exec taskset -c "${core}" cargo bench --all-features "${select[@]}" -- "${flag}" before "$@"
        ;;
    *)
        printf 'bench.sh: unknown mode "%s" (run `just bench help`)\n' "${mode}" >&2
        exit 2
        ;;
esac
