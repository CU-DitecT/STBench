"""Check that a generated inD dataset matches the reference outputs exactly.

    python -m preprocessing.ind.verify [--config ...] [--write]

Same digests as preprocessing.pneuma.verify, with the inD config as default.
"""
import sys

from preprocessing.pneuma.verify import main

if __name__ == "__main__":
    if not any(arg == "--config" or arg.startswith("--config=") for arg in sys.argv[1:]):
        sys.argv[1:1] = ["--config", "preprocessing/ind/config.yaml"]
    main()
