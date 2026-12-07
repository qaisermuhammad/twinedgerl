#!/usr/bin/env bash
# Download the two Alibaba cluster-trace-v2018 files this study needs, verify
# their SHA-256 checksums and extract them into data/alibaba_traces/.
#
#   bash scripts/download_alibaba_v2018.sh
#
# Source and checksums: https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md
set -euo pipefail

BASE="http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/data/alibaba_traces"
mkdir -p "$DEST"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

while read -r name expected; do
  echo "Downloading $name ..."
  curl -L --fail --retry 5 -C - -o "$DEST/$name" "$BASE/$name"
  got="$(sha256 "$DEST/$name")"
  if [ "$got" != "$expected" ]; then
    echo "Checksum mismatch for $name (got $got). Delete it and retry." >&2; exit 1
  fi
  echo "  sha256 OK"
  tar -xzf "$DEST/$name" -C "$DEST"
done <<'EOF'
machine_meta.tar.gz b5b1b786b22cd413a3674b8f2ebfb2f02fac991c95df537f363ef2797c8f6d55
batch_task.tar.gz 7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6
EOF

for csv in batch_task.csv machine_meta.csv; do
  [ -f "$DEST/$csv" ] || { echo "$csv not found in $DEST after extraction" >&2; exit 1; }
done
echo "[OK] Raw trace files are in $DEST. Next: python scripts/prepare_data.py"
