#!/bin/bash
# deploy.sh <file>... : copy to Nexus nexus/ atomically (tmp name + rename), so running tasks keep reading the old inode
H=nexusvulcan00.umiacs.umd.edu; D=/fs/nexus-projects/megascenesdata/mem27_v/nexus
for f in "$@"; do scp -q "$f" "$H:$D/.$(basename $f).new" && ssh -o BatchMode=yes $H "mv -f $D/.$(basename $f).new $D/$(basename $f)"; done 2>&1 | grep -v -E "post-quantum|pq.html|vulnerable" || true
