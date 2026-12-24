#!/usr/bin/env bash
# Copyright (c) KIOXIA Corporation. All rights reserved.
# Licensed under the MIT license.
set -euo pipefail

# -------------------- CONFIG --------------------
BUNDLE_NAME="benchmark_float_qps_bundle"
ARCHIVE_NAME="${BUNDLE_NAME}.tar.gz"
BIN_DIR="bin"
LIB_DIR="lib"
README_FILE="README.md"
WRAPPER_SCRIPT="run.sh"

# Path to your benchmark executable
BENCH_EXEC="./Release/benchmark/benchmark_float_qps"

# Env var defaults (for README generation)
declare -A ENV_VARS=(
  ["BENCH_DATASET"]="sift-128-euclidean # Dataset name without .hdf5. File <BENCH_DATASET>.hdf5 must exist next to the executable"
  ["MAX_DEGREE"]="64 # Maximum graph degree"
  ["INLINE_PQ"]="-1 # Inline PQ mode (-1 for auto inline PQ)"
  ["PQ_CODE_BUDGET_GB"]="Computed # PQ memory budget in GB"
  ["BUILD_DRAM_BUDGET_GB"]="5.0 # DRAM budget in GB during index build"
  ["BEAMWIDTH"]="8 # Beam width during ANN search"
  ["NUM_ENTRY_POINTS"]="1000 # Number of search entry points"
  ["NUM_SEARCH_THREADS"]="48 # Number of threads to use during search(default 48)"
  ["PQ_CACHE_SIZE"]=0" # The size of(static) pq cache in bytes , default 0"
  ["PQ_READ_PAGE_CACHE_SIZE"]=5242880" # The size of PQ IO cache(dynamic), default 5m"
  ["REARRANGE"]=1" # enable rearrange, default 1- enabled"
  ["DISK_PQ_DIMS"]=0" # disk pq dimension defailt 0- full precesion, set to 0.25*dim for compression by quarter"
)

# -------------------- CLEAN & CREATE --------------------
rm -rf "$BUNDLE_NAME"
mkdir -p "$BUNDLE_NAME/$BIN_DIR"
mkdir -p "$BUNDLE_NAME/$LIB_DIR"

# -------------------- COPY BIN --------------------
cp "$BENCH_EXEC" "$BUNDLE_NAME/$BIN_DIR/"

# -------------------- COPY TRANSITIVE LIBS --------------------
echo "Collecting shared library dependencies..."
copy_libs() {
    local file="$1"
    local lib
    ldd "$file" | awk '/=>/{print $3}' | while read -r lib; do
        [[ -z "$lib" ]] && continue
        [[ "$lib" == "not" ]] && continue   # skip missing libs
        [[ "$lib" == "statically"* ]] && continue
        # Only copy if not a system lib in /lib or /usr/lib
        if [[ "$lib" != /lib/* && "$lib" != /usr/lib/* ]]; then
            cp -n "$lib" "$BUNDLE_NAME/$LIB_DIR/" 2>/dev/null || true
            # recurse
            copy_libs "$lib"
        fi
    done
}

copy_libs "$BUNDLE_NAME/$BIN_DIR/benchmark_float_qps"

# -------------------- CREATE WRAPPER --------------------
cat > "$BUNDLE_NAME/$WRAPPER_SCRIPT" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <test-name>"
  echo "Example: $0 sift-128-euclidean"
  exit 1
fi

TEST_NAME_RAW="$1"
TEST_NAME_UPPER=$(echo "$TEST_NAME_RAW" | tr '[:lower:]' '[:upper:]')

DIR="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH="$DIR/lib:${LD_LIBRARY_PATH:-}"

exec "$DIR/bin/benchmark_float_qps" \
  --gtest_filter="Benchmark_float_qps.TEST_${TEST_NAME_UPPER}"
EOF

chmod +x "$BUNDLE_NAME/$WRAPPER_SCRIPT"

# -------------------- CREATE README --------------------
cat > "$BUNDLE_NAME/$README_FILE" << EOF
# benchmark_float_qps

Self-contained benchmark executable for Knowhere / Milvus ANN QPS benchmarking.

---

## Running

Run the benchmark using:

\`\`\`bash
./run.sh [benchmark arguments]
\`\`\`

---

## Dataset location (REQUIRED)

The dataset file must reside next to run.sh.

The default dataset is \`${ENV_VARS[BENCH_DATASET]%%#*}\`.
If you override the BENCH_DATASET env var, the dataset file must exist as:

\`/<BENCH_DATASET>.hdf5\`

---

## Environment variable configuration

All configuration is controlled via environment variables.
If unset or empty, the default value is used. Otherwise, the value overrides the default.

| Variable | Default | Description |
|----------|---------|-------------|
EOF

for var in "${!ENV_VARS[@]}"; do
    default="${ENV_VARS[$var]%%#*}"
    desc="${ENV_VARS[$var]#*#}"
    echo "| \`${var}\` | \`${default}\` | ${desc} |" >> "$BUNDLE_NAME/$README_FILE"
done

cat >> "$BUNDLE_NAME/$README_FILE" << EOF

---

## Example

\`\`\`bash
export BENCH_DATASET=sift-128-euclidean
export MAX_DEGREE=64
export INLINE_PQ=-1
export BUILD_DRAM_BUDGET_GB=5.0
export BEAMWIDTH=8
export NUM_ENTRY_POINTS=1000

./run.sh
\`\`\`
EOF

# -------------------- CREATE ARCHIVE --------------------
tar -czf "$ARCHIVE_NAME" "$BUNDLE_NAME"

echo "Bundle created: $ARCHIVE_NAME"
echo "Run it with ./${BUNDLE_NAME}/run.sh (place <BENCH_DATASET>.hdf5 next to the executable)"
