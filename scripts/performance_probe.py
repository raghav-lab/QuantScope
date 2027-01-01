"""Repeatable synthetic workload for local QuantScope performance comparisons."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from quantscope.data.database import MarketCache
from quantscope.ml.pipeline import evaluate_models, make_dataset
from quantscope.risk.stress import simulate_stress
from quantscope.simulation.replay import ReplayConfig, ReplayEngine


def _bars(seed: int, count: int, start: str, symbol: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=count)
    close = 100 * np.exp(np.cumsum(rng.normal(.0003, .012, count)))
    open_ = close * (1 + rng.normal(0, .003, count))
    frame = pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.01,
        "Low": np.minimum(open_, close) * .99, "Close": close,
        "Volume": rng.integers(100_000, 1_000_000, count).astype(float)}, index=dates)
    frame.index.name = "Date"
    return frame


def _rss_megabytes(pid: int) -> float | None:
    try:
        value = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(value) / 1024 if value else None
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def _unused_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _app_timings(entrypoint: str, repo_root: Path) -> dict[str, float | None]:
    port = _unused_port()
    with tempfile.TemporaryDirectory(prefix="quantscope-benchmark-") as temp_dir:
        environment = os.environ.copy()
        environment["QUANTSCOPE_HOME"] = str(Path(temp_dir) / "app-home")
        environment["PYTHONPATH"] = str(repo_root)
        app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", entrypoint,
            "--server.address=127.0.0.1", f"--server.port={port}", "--server.headless=true"],
            cwd=repo_root, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        samples: list[float] = []
        start = time.perf_counter()
        ready_ms = None
        page_ms = None
        browser = None
        try:
            deadline = time.perf_counter() + 30
            while time.perf_counter() < deadline:
                sample = _rss_megabytes(app.pid)
                if sample is not None:
                    samples.append(sample)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=.25) as response:
                        if response.status == 200:
                            ready_ms = (time.perf_counter() - start) * 1000
                            break
                except Exception:
                    time.sleep(.05)
            if ready_ms is not None:
                from playwright.sync_api import sync_playwright

                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(headless=True)
                    page = browser.new_page(viewport={"width": 1440, "height": 1000})
                    load_started = time.perf_counter()
                    page.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded", timeout=20_000)
                    page.get_by_text("Market Time Machine", exact=True).first.wait_for(timeout=30_000)
                    page_ms = (time.perf_counter() - load_started) * 1000
                    for _ in range(8):
                        sample = _rss_megabytes(app.pid)
                        if sample is not None:
                            samples.append(sample)
                        time.sleep(.05)
                    browser.close()
                    browser = None
        except Exception as exc:
            print(f"Dashboard probe unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            if browser is not None:
                browser.close()
            app.terminate()
            try:
                app.wait(timeout=5)
            except subprocess.TimeoutExpired:
                app.kill()
        return {"app_start_to_health_ms": round(ready_ms, 1) if ready_ms is not None else None,
                "dashboard_first_content_ms": round(page_ms, 1) if page_ms is not None else None,
                "app_sampled_peak_rss_mb": round(max(samples), 1) if samples else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrypoint", default="app.py", help="Streamlit entry file to launch")
    args = parser.parse_args()
    root = REPO_ROOT
    rng = np.random.default_rng(1701)
    bars = _bars(1701, 800, "2020-01-01", "SYNTHETIC")
    start = time.perf_counter()
    features, target = make_dataset(bars)
    table, _, fitted = evaluate_models(features, target, seed=17)
    training_ms = (time.perf_counter() - start) * 1000
    model = fitted["selected_model"]
    sample = features.iloc[[-1]]
    for _ in range(10):
        model.predict_proba(sample)
    start = time.perf_counter()
    for _ in range(100):
        model.predict_proba(sample)
    prediction_ms = (time.perf_counter() - start) * 10

    replay_market = {f"DEMO_EQ_{number}": _bars(2000 + number, 500, "2020-01-01", "DEMO")
                     for number in range(1, 5)}
    replay = ReplayEngine(replay_market, ReplayConfig(start_date="2020-01-01", ml_min_train=252))
    start = time.perf_counter()
    for _ in range(10):
        replay.advance("week")
    replay_ms = (time.perf_counter() - start) * 1000

    returns = pd.DataFrame(rng.normal(.0003, .015, (800, 4)), index=bars.index,
                           columns=list(replay_market))
    start = time.perf_counter()
    stress = simulate_stress(returns, [.25] * 4, simulations=2500, horizon=21,
                             method="block_bootstrap", seed=17)
    stress_ms = (time.perf_counter() - start) * 1000
    with tempfile.TemporaryDirectory(prefix="quantscope-cache-benchmark-") as temp_dir:
        cache = MarketCache(Path(temp_dir) / "cache.sqlite3")
        start = time.perf_counter()
        cache.put("SYNTHETIC", bars)
        cache_write_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        cached, _ = cache.get("SYNTHETIC", bars.index[0].date().isoformat(),
                              bars.index[-1].date().isoformat())
        cache_read_ms = (time.perf_counter() - start) * 1000

    results = {
        "workload": {"seed": 1701, "model_rows": len(bars), "model_features": features.shape[1],
                     "replay_assets": len(replay_market), "replay_sessions": 50,
                     "stress_paths": len(stress.simulated_returns), "stress_horizon": stress.horizon,
                     "cache_rows": len(cached)},
        "model_training_and_evaluation_ms": round(training_ms, 1),
        "single_row_prediction_mean_100_ms": round(prediction_ms, 4),
        "replay_4_assets_50_sessions_ms": round(replay_ms, 1),
        "stress_2500_paths_21_sessions_ms": round(stress_ms, 1),
        "sqlite_cache_write_800_rows_ms": round(cache_write_ms, 1),
        "sqlite_cache_read_800_rows_ms": round(cache_read_ms, 1),
        "model_rows_returned": len(table),
        **_app_timings(args.entrypoint, root),
    }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
