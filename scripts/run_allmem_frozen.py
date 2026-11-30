"""All-Mem on the frozen setup: full histories, counted writer LLM, bundles in the shared contract."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the allmem/ package lives at the repo root

from mem27.baselines.allmem_frozen import main  # noqa: E402

if __name__ == "__main__":
    main()
