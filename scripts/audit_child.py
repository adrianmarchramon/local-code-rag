"""Audit child (Phase 4, Step 3): load the reranker through the fence, score synthetic pairs,
then stay alive so that a delayed telemetry upload would have time to show. Run only by
``scripts/audit_reranker.py``, inside ``bwrap --unshare-net`` and ``strace``. Prints counts."""

from __future__ import annotations

import json
import os
import sys
import time

from src.retrieval.reranker import Candidate, load_reranker


def main() -> int:
    hold = float(sys.argv[1])
    reranker = load_reranker()
    candidates = [
        Candidate("a", "src/auth.py", "verify_token", "def verify_token(t):\n    return t == KEY"),
        Candidate("b", "src/rows.py", None, "def read_rows(path):\n    return []"),
    ]
    result = reranker.rerank("how is an access token checked?", candidates, top_n=2)
    time.sleep(hold)
    sys.stdout.write(
        json.dumps(
            {
                "scored": result.scored,
                "top": result.ranked[0].node_id,
                "telemetry_env": os.environ.get("ORT_DISABLE_TELEMETRY"),
                "held_s": hold,
            }
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
