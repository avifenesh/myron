#!/usr/bin/env python3
"""Run the oMLX CLI with a thread that logs MLX's live and pooled bytes every second (file in MEMLOG)."""
import os, sys, threading, time
import mlx.core as mx
def sample():
    with open(os.environ["MEMLOG"], "a", buffering=1) as fh:
        while True:
            fh.write(f"{time.strftime('%H:%M:%S')} active={mx.get_active_memory() / 2**30:.2f} cache={mx.get_cache_memory() / 2**30:.2f}\n")
            time.sleep(1)
threading.Thread(target=sample, daemon=True).start()
from omlx.cli import main
sys.argv[0] = "omlx"
sys.exit(main())
