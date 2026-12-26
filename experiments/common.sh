# Sourced by every UPMEM experiment script.
#   OUT              output directory (default: out/<script name>)
#   TIMING_ONLY      set for kernels that compute wrong results on purpose, to skip the correctness checks
#   HEPIM_BAD_RANKS  comma-separated faulty DPU ranks of your system (default: none)
set -uo pipefail
: "${UPMEM_HOME:?UPMEM_HOME is not set. Run: source <upmem-sdk>/upmem_env.sh}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="$ROOT/build/benchmarks"
[ -x "$BENCH/seal_paper" ] || { echo "Benchmarks not found in $BENCH. Run ./build.sh first." >&2; exit 1; }
OUT="${OUT:-$ROOT/out/$(basename "$0" .sh)}"
mkdir -p "$OUT"
FAILED=0

# run <output name> <command...>: CSV to <name>.csv, messages to <name>.err
run() {
    local name=$1; shift
    echo "[$(date +%T)] $name"
    if ! env "$@" > "$OUT/$name.csv" 2> "$OUT/$name.err"; then
        echo "  failed, see $OUT/$name.err" >&2; FAILED=1
    elif [ -z "${TIMING_ONLY:-}" ] && grep -q 'FAIL' "$OUT/$name.csv"; then
        echo "  a correctness check reported FAIL, see $OUT/$name.csv" >&2; FAILED=1
    fi
}
finish() { echo "Results are in $OUT"; exit $FAILED; }
