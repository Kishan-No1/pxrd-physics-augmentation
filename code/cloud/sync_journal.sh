#!/bin/bash
# Send what the journal-extension training runs need to a rented GPU pod, and
# nothing measured.
#
# Usage:
#   bash cloud/sync_journal.sh root@<HOST> <PORT> [remote-dir]
#
# Differs from sync_to_instance.sh (the conference runs) in one way that
# matters: it never sends training/real_data, training/real_data20, Exp_data or
# any measured-pattern file. The pre-registration (5.2 Exposure, 10) forbids
# measured patterns on the pods, the original 20 included. The script checks
# its own send list before sending, and checks the pod afterwards, because a
# network volume left over from the conference runs may still hold them.
set -euo pipefail

REMOTE="${1:?usage: sync_journal.sh user@host [ssh-port] [remote-dir]}"
PORT="${2:-22}"
REMOTE_DIR="${3:-/workspace/cod}"
TRANSFER_LIST="${TRANSFER_LIST:-cloud/transfer_files_papersplit.txt}"
SKIP_IMAGES="${SKIP_IMAGES:-0}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

CODE=(training/*.py training/tests/ training/scripts/ cloud/ preprocessing/simpod/ preprocessing/scripts/)
DATA=(training/output/folds_papersplit.parquet
      training/output/patterns_f16_papersplit.npy
      training/output/patterns_f16_papersplit.order.parquet)

echo "=== 0/3: send list contains no measured data ==="
FORBIDDEN='(^|/)(real_data[^/]*|Exp_data)(/|$)|\.(xy|xye|brml|raw)$'
if printf '%s\n' "${CODE[@]}" "${DATA[@]}" | grep -E -q "$FORBIDDEN" \
   || grep -E -q "$FORBIDDEN" "$TRANSFER_LIST"; then
  echo "FATAL: the send list names measured data. Nothing was sent."; exit 2
fi
echo "  ok"

echo "=== 1/3: code, the papersplit fold table and the clean pattern cache ==="
rsync -rlptDvz --progress --no-o --no-g -e "ssh -p $PORT" --relative \
    --exclude '__pycache__' "${CODE[@]}" "${DATA[@]}" "$REMOTE:$REMOTE_DIR/"

echo "=== 2/3: clean papersplit images ($(wc -l < "$TRANSFER_LIST" | tr -d ' ') files) ==="
if [ "$SKIP_IMAGES" = "1" ]; then
  echo "    (SKIP_IMAGES=1: images assumed already on the volume)"
else
  tar -cf - --files-from="$TRANSFER_LIST" \
    | ssh -p "$PORT" -o Compression=no "$REMOTE" \
          "mkdir -p $REMOTE_DIR && tar -xf - --no-same-owner -C $REMOTE_DIR && echo TAR_DONE"
fi

echo "=== 3/3: the pod holds no measured data ==="
ssh -p "$PORT" "$REMOTE" "cd $REMOTE_DIR && \
  found=\$(ls -d training/real_data training/real_data20 Exp_data 2>/dev/null || true); \
  if [ -n \"\$found\" ]; then \
    echo 'FATAL: measured data on the pod (probably left by the conference runs):'; echo \"\$found\"; \
    echo 'Delete it there before training: rm -rf training/real_data training/real_data20 Exp_data'; exit 2; \
  fi; echo '  none present'; \
  echo -n '  clean images: ' && find preprocessing/output/radial -name '*.png' | wc -l"

echo
echo "SYNC COMPLETE. On the pod:"
echo "  cd $REMOTE_DIR && bash cloud/setup_instance.sh"
echo "  GROUP=A WORKERS=16 SHUTDOWN_WHEN_DONE=1 nohup bash cloud/run_journal.sh > journal_A.log 2>&1 &"
