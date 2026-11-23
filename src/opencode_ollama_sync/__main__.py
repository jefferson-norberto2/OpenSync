"""Entry point for running OpenCode Ollama Sync as a script, module, or frozen app."""

from __future__ import annotations

from pathlib import Path
import sys

if __package__ is None and not getattr(sys, "frozen", False):
    src_dir = str(Path(__file__).resolve().parent.parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

from opencode_ollama_sync.gui import main

if __name__ == "__main__":
    main()
