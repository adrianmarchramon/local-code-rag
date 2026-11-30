"""NEGATIVE CONTROL of the telemetry audit (Phase 4, Step 3; owner's decision F4-Q8).

Imports onnxruntime WITHOUT the fence and without ORT_DISABLE_TELEMETRY, on purpose, so the
audit can prove it is able to see telemetry: its device ID and event queue must appear in
the sandbox's temporary cache. It is the one file besides src/retrieval/ort_loader.py that
imports onnxruntime (allowed by tests/test_ort_fence.py), and scripts/audit_reranker.py only
ever runs it inside ``bwrap --unshare-net`` with a temporary HOME, so nothing can leave.
"""

from __future__ import annotations

import os
import sys
import time


def main() -> int:
    if os.environ.get("LOCAL_CODE_RAG_AUDIT_SANDBOX") != "1":
        sys.stderr.write("refusing to run outside the audit's network-less sandbox\n")
        return 2
    # Unfenced on purpose (the negative control); onnxruntime ships no type information.
    import onnxruntime  # type: ignore[import-untyped]  # noqa: F401

    time.sleep(float(sys.argv[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
