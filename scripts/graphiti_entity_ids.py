"""Make Graphiti bundles readable by the shared reader before scoring.

Graphiti returns entity summaries whose note ids look like ``<history>:entity:<uuid8>``. The shared reader parses
the last id field as a turn index, so a hex suffix fails. This rewrites each such id to ``<history>:entity:-<k>``
(k = 2, 3, ... within each bundle; never -1, which the metrics read as a session parent). Passages, order, scores
and every other id are unchanged, entity items still earn no turn or session recall, and the reader shows them as
plain memory text. ``trace.entity_ids_rewritten`` records how many ids were rewritten in each bundle.

Used for ``runs/graphiti-locomo-t1`` (graphiti-core 0.31.2 with Kuzu, writer temperature 1.0):

  python scripts/graphiti_entity_ids.py runs/graphiti-locomo-t1/bundles.original.jsonl \\
      runs/graphiti-locomo-t1/bundles.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def rewrite(bundle: dict) -> tuple[dict, int]:
    k, ids = 2, []
    for note_id in bundle["note_ids"]:
        if ":entity:" in note_id:
            ids.append(f"{note_id.split(':entity:')[0]}:entity:-{k}")
            k += 1
        else:
            ids.append(note_id)
    bundle["note_ids"] = ids
    bundle.setdefault("trace", {})["entity_ids_rewritten"] = k - 2
    return bundle, k - 2


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", type=Path, help="bundles.jsonl as delivered")
    parser.add_argument("dst", type=Path, help="rewritten bundles.jsonl")
    args = parser.parse_args(argv)
    out, total = [], 0
    for line in args.src.read_text().splitlines():
        bundle, n = rewrite(json.loads(line))
        out.append(json.dumps(bundle))
        total += n
    args.dst.write_text("\n".join(out) + "\n")
    print(f"rewrote {total} entity ids in {len(out)} bundles")


if __name__ == "__main__":
    main()
