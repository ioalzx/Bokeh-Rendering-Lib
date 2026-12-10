#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

if [[ $# -ne 4 ]]; then
    echo "Usage: bash benchmarks/run.sh BASELINE_BUILD OPTIMIZED_BUILD SAMPLES OUTPUT" >&2
    exit 2
fi
baseline=$1/bokeh_from_depth
optimized=$2/bokeh_from_depth
samples=$3
output=$4
mkdir -p "$output"

render() {
    local variant=$1 kernel=$2 threads=$3
    local input="$samples/kernel_${kernel}.png"
    local result="$output/${variant}-${kernel}-${threads}.png"
    if [[ $variant == baseline ]]; then
        "$baseline" "$samples/source.jpg" "$samples/depth.png" "$input" "$result" "$threads"
    else
        "$optimized" --source "$samples/source.jpg" --depth "$samples/depth.png" \
            --kernel "$input" --output "$result" --focus 0.4 --aperture 1 \
            --blur-strength 0.03 --threads "$threads"
    fi
}

measure() {
    local variant=$1 kernel=$2 threads=$3
    local log="$output/${variant}-${kernel}-${threads}.log"
    local line
    line=$(render "$variant" "$kernel" "$threads")
    printf '%s kernel_%s threads=%s %s\n' "$variant" "$kernel" "$threads" "$line"
    printf '%s\n' "$line" | awk '/rendered in/ { print $(NF-1) }' >>"$log"
}

for kernel in 1 2; do
    for threads in 1 4; do
        render baseline "$kernel" "$threads" >/dev/null
        render optimized "$kernel" "$threads" >/dev/null
        for variant in baseline optimized; do
            : >"$output/${variant}-${kernel}-${threads}.log"
        done
        for ((run=1; run<=5; ++run)); do
            if ((run % 2)); then
                measure baseline "$kernel" "$threads"
                measure optimized "$kernel" "$threads"
            else
                measure optimized "$kernel" "$threads"
                measure baseline "$kernel" "$threads"
            fi
        done
        for variant in baseline optimized; do
            printf '%s kernel_%s threads=%s median %s s\n' "$variant" "$kernel" "$threads" \
                "$(sort -n "$output/${variant}-${kernel}-${threads}.log" | sed -n '3p')"
        done
        "$2/bokeh_e2e" --compare "$output/baseline-${kernel}-${threads}.png" \
            "$output/optimized-${kernel}-${threads}.png"
    done
done
