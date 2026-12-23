#!/bin/bash
# Wait for the next finished browser download in a zips folder, test it, and file it under a person key.
# Usage: file_zip.sh <zips-dir> <person-key> <batch-name> [expected-file-count]
# e.g.   file_zip.sh data/zips A batch01 412
set -u
[ $# -ge 3 ] || { echo "usage: $0 <zips-dir> <person-key> <batch-name> [expected-file-count]"; exit 2; }
cd "$1" || exit 1
key=$2; name=$3; expect=${4:-}
mkdir -p "$key"
start=$(date +%s)
while true; do
  if ! ls *.crdownload *.part >/dev/null 2>&1; then
    z=$(ls -t *.zip 2>/dev/null | head -1)
    if [ -n "$z" ]; then
      sleep 5
      out=$(python3 - "$z" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
bad = z.testzip()
n = sum(1 for i in z.infolist() if not i.is_dir())
print(f"{'BAD:' + bad if bad else 'OK'} {n}")
PY
)
      status=${out%% *}; n=${out##* }
      dest="$key/$name.zip"
      mv "$z" "$dest"
      echo "$(date +%T) $z -> $dest  files=$n expected=${expect:-?} $status" | tee -a move.log
      [ -n "$expect" ] && [ "$n" != "$expect" ] && echo "COUNT MISMATCH" | tee -a move.log
      exit 0
    fi
  fi
  [ $(( $(date +%s) - start )) -gt 7200 ] && { echo "TIMEOUT: no finished zip after 2 hours"; exit 1; }
  sleep 10
done
