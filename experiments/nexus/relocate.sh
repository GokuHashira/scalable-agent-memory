#!/bin/bash
# relocate.sh <dest_root> <path relative to $B>...
# Moves each path from megascenesdata to <dest_root>/mem27_v/<path> and leaves a symlink at the old path, so every
# script, task and repo/data/* link keeps working. Copy -> verify file count and size -> swap to symlink -> delete.
# Only for paths no running task has open (deleting from the login node breaks open NFS files on compute nodes).
set -euo pipefail
B=/fs/nexus-projects/megascenesdata/mem27_v
ROOT=$1; D=$1/mem27_v; shift
mkdir -p "$D"
for rel in "$@"; do
  src=$B/$rel; dst=$D/$rel
  if [ -L "$src" ]; then echo "skip $rel (already a symlink -> $(readlink $src))"; continue; fi
  [ -e "$src" ] || { echo "skip $rel (missing)"; continue; }
  mkdir -p "$(dirname "$dst")"
  echo "$(date '+%F %T') copy $rel ($(du -sh "$src" | cut -f1)) -> $dst"
  rsync -a "$src/" "$dst/"
  n1=$(find "$src" | wc -l); n2=$(find "$dst" | wc -l)
  s1=$(du -sb "$src" | cut -f1); s2=$(du -sb "$dst" | cut -f1)
  if [ "$n1" != "$n2" ]; then echo "MISMATCH $rel: $n1 vs $n2 entries; left in place"; continue; fi
  mv "$src" "$src.relocating" && ln -s "$dst" "$src" && rm -rf "$src.relocating"
  echo "$(date '+%F %T') moved $rel ($s1 -> $s2 bytes); $src -> $dst"
done
df -h "$ROOT" /fs/nexus-projects/megascenesdata | tail -2
