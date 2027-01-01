"""Streamlit Cloud entry point for the isolated synthetic public demo."""

from __future__ import annotations

import os

def main() -> None:
    os.environ["QUANTSCOPE_MODE"] = "public_demo"
    from app import main as run_app

    run_app()

if __name__ == "__main__":
    main()
