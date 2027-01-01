"""Manual Playwright UI smoke sweep for the local Streamlit public demo.

Start the app with ``QUANTSCOPE_MODE=public_demo streamlit run public_demo.py``
then run ``python scripts/ui_smoke.py``. Playwright is an optional local tool.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import Browser, Page, sync_playwright

ROUTES = (
    "dashboard", "market-overview", "stock-explorer", "machine-learning",
    "ai-explanations", "model-reliability", "news-sentiment", "time-machine",
    "human-vs-ai", "strategy-backtesting", "portfolio-optimizer", "risk-analytics",
    "stress-simulator", "research-reports", "learn-finance", "methodology",
)
VIEWPORTS = (
    (1920, 1080), (1440, 900), (1366, 768), (1280, 800),
    (1024, 768), (768, 1024), (390, 844), (360, 800),
)
SCREENSHOT_ROUTES = ("dashboard", "time-machine", "human-vs-ai", "risk-analytics")


def page_errors(page: Page) -> list[str]:
    exception = page.locator('[data-testid="stException"]')
    return exception.all_text_contents() if exception.count() else []


def wait_for_page(page: Page, url: str, path: str) -> str:
    destination = url.rstrip("/") if path == "dashboard" else f"{url.rstrip('/')}/{path}"
    page.goto(destination or "/", wait_until="domcontentloaded", timeout=60_000)
    page.locator("main h1").wait_for(timeout=60_000)
    page.wait_for_timeout(400)
    errors = page_errors(page)
    if errors:
        raise AssertionError(f"{path} raised a Streamlit exception: {errors[0][:500]}")
    return page.locator("main h1").first.inner_text().strip()


def navigate_sidebar(page: Page, group: str, destination: str) -> None:
    sidebar = page.locator('[data-testid="stSidebar"]')
    link = sidebar.get_by_role("link", name=destination)
    if not link.is_visible():
        sidebar.get_by_text(group, exact=True).click()
    link.click()


def sweep(browser: Browser, url: str, screenshots: Path) -> list[dict[str, object]]:
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
    page_errors_seen: list[str] = []
    page.on("pageerror", lambda error: page_errors_seen.append(str(error)))
    results: list[dict[str, object]] = []
    for route in ROUTES:
        page.set_viewport_size({"width": 1440, "height": 900})
        heading = wait_for_page(page, url, route)
        if route in SCREENSHOT_ROUTES:
            page.screenshot(path=str(screenshots / f"{route}-1440.png"), full_page=True)
        for width, height in VIEWPORTS:
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_timeout(400)
            measurements = page.evaluate("""() => ({
                viewport: window.innerWidth,
                document: document.documentElement.scrollWidth,
                body: document.body.scrollWidth,
                main: document.querySelector('main')?.getBoundingClientRect().width ?? 0,
                sidebarRight: document.querySelector('[data-testid="stSidebar"]')?.getBoundingClientRect().right ?? -999,
                h1: (() => { const box = document.querySelector('main h1')?.getBoundingClientRect();
                    return box ? {left: box.left, right: box.right, width: box.width} : null; })(),
                sidebarVisible: !!document.querySelector('[data-testid="stSidebar"]')?.getClientRects().length
            })""")
            overflow = max(measurements["document"], measurements["body"]) > width + 4
            sidebar_overlay = width <= 768 and measurements["sidebarRight"] > 1
            heading_outside = measurements["h1"] and (
                measurements["h1"]["left"] < -4 or measurements["h1"]["right"] > width + 4)
            results.append({"route": route, "heading": heading, "width": width, "height": height,
                            "horizontal_overflow": overflow, "heading_outside": bool(heading_outside),
                            "sidebar_overlay": sidebar_overlay,
                            "main_width": round(measurements["main"], 1)})
            if route in SCREENSHOT_ROUTES and (width, height) == (390, 844):
                page.screenshot(path=str(screenshots / f"{route}-390.png"), full_page=True)
        if page_errors_seen:
            raise AssertionError(f"Browser JavaScript error on {route}: {page_errors_seen[-1]}")
    page.close()
    return results


def journeys(browser: Browser, url: str, screenshots: Path) -> dict[str, object]:
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    wait_for_page(page, url, "dashboard")

    page.get_by_role("button", name="Next", exact=True).click()
    page.wait_for_function("document.querySelector('main')?.innerText.includes('Step 2 of 7')")
    tour_next = "Step 2 of 7" in page.locator("main").inner_text()
    page.get_by_role("button", name="Previous", exact=True).click()
    page.wait_for_function("document.querySelector('main')?.innerText.includes('Step 1 of 7')")
    tour_previous = "Step 1 of 7" in page.locator("main").inner_text()
    page.get_by_role("button", name="Skip tour").click()
    page.get_by_role("button", name="Restart the 60-second tour").wait_for()
    tour_skip = page.get_by_role("button", name="Restart the 60-second tour").count() == 1
    page.get_by_role("button", name="Restart the 60-second tour").click()
    page.wait_for_function("document.querySelector('main')?.innerText.includes('Step 1 of 7')")
    tour_restart = "Step 1 of 7" in page.locator("main").inner_text()

    mode_labels = page.locator('[data-testid="stSidebar"] label')
    mode_labels.filter(has_text="Advanced").click()
    page.wait_for_timeout(350)
    advanced = page.get_by_role("radio", name="Advanced").is_checked()
    mode_labels.filter(has_text="Beginner").click()
    page.wait_for_timeout(350)
    beginner = page.get_by_role("radio", name="Beginner").is_checked()

    navigate_sidebar(page, "Simulations", "Market Time Machine")
    page.locator("main h1").filter(has_text="Market Time Machine").wait_for()
    page.get_by_role("button", name="Start Quick Simulation").click()
    page.get_by_role("button", name="Schedule virtual buy").wait_for(timeout=60_000)
    page.reload(wait_until="domcontentloaded", timeout=60_000)
    page.get_by_role("button", name="Schedule virtual buy").wait_for(timeout=60_000)
    refresh_preserved = page.get_by_role("button", name="Start Quick Simulation").count() == 0
    isolated_page = browser.new_page(viewport={"width": 1280, "height": 800})
    wait_for_page(isolated_page, url, "human-vs-ai")
    session_isolated = "Start a Market Time Machine session" in isolated_page.locator("main").inner_text()
    isolated_page.close()
    page.screenshot(path=str(screenshots / "time-machine-active-1440.png"),
                    full_page=True)
    page.get_by_role("button", name="Schedule virtual buy").click()
    page.get_by_text("Your virtual trade is pending", exact=False).wait_for(timeout=10_000)
    pending = "Your virtual trade is pending" in page.locator("main").inner_text()
    page.set_viewport_size({"width": 390, "height": 844})
    pending_notice = page.get_by_text("Your virtual trade is pending", exact=False)
    pending_notice.scroll_into_view_if_needed()
    page.wait_for_timeout(400)
    page.screenshot(path=str(screenshots / "time-machine-pending-390.png"))
    page.set_viewport_size({"width": 1440, "height": 900})
    page.wait_for_timeout(400)
    page.get_by_role("button", name="Next trading day").click()
    page.get_by_text("Your virtual trade is pending", exact=False).wait_for(state="detached", timeout=10_000)
    filled = "Your virtual trade is pending" not in page.locator("main").inner_text()
    navigate_sidebar(page, "Simulations", "Human vs AI")
    page.locator("main h1").filter(has_text="Human vs AI").wait_for(timeout=60_000)
    page.get_by_text("What happened in this run", exact=True).wait_for(timeout=60_000)
    page.wait_for_timeout(400)
    page.screenshot(path=str(screenshots / "human-vs-ai-active-1440.png"),
                    full_page=True)
    comparison = "What happened in this run" in page.locator("main").inner_text()
    if page_errors(page):
        raise AssertionError(page_errors(page)[0][:500])

    page.goto(f"{url.rstrip('/')}/strategy-backtesting", wait_until="domcontentloaded", timeout=60_000)
    page.locator("main h1").filter(has_text="Strategy Backtesting").wait_for(timeout=60_000)
    page.get_by_role("button", name="Run virtual backtest").click()
    page.get_by_text("After-cost strategy results", exact=True).wait_for(timeout=60_000)
    backtest = "After-cost strategy results" in page.locator("main").inner_text()

    page.goto(f"{url.rstrip('/')}/stress-simulator", wait_until="domcontentloaded", timeout=60_000)
    page.locator("main h1").filter(has_text="Stress Simulator").wait_for(timeout=60_000)
    page.get_by_role("button", name="Run stress simulation").click()
    page.get_by_text("VaR loss cutoff", exact=True).wait_for(timeout=60_000)
    stress = "VaR loss cutoff" in page.locator("main").inner_text()

    page.goto(f"{url.rstrip('/')}/research-reports", wait_until="domcontentloaded", timeout=60_000)
    page.locator("main h1").filter(has_text="Research Reports").wait_for(timeout=60_000)
    with page.expect_download(timeout=30_000) as pdf_event:
        page.get_by_role("button", name="Download PDF report").click()
    pdf_download = pdf_event.value.suggested_filename
    with page.expect_download(timeout=30_000) as csv_event:
        page.get_by_role("button", name="Download CSV fact register").click()
    csv_download = csv_event.value.suggested_filename
    downloads = pdf_download == "quantscope_research_report.pdf" and csv_download == "quantscope_research_report.csv"
    if page_errors(page):
        raise AssertionError(page_errors(page)[0][:500])

    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(url.rstrip("/"), wait_until="domcontentloaded", timeout=60_000)
    page.locator("main h1").wait_for(timeout=60_000)
    page.wait_for_timeout(400)
    mobile_nav_closed = page.get_by_role("button", name="Expand sidebar").count() == 1
    page.get_by_role("button", name="Expand sidebar").click()
    navigate_sidebar(page, "Resources", "Learn Finance")
    page.locator("main h1").filter(has_text="Learn Finance").wait_for(timeout=60_000)
    mobile_nav_works = page.locator("main h1").inner_text() == "Learn Finance"
    page.close()
    return {"tour_next": tour_next, "tour_previous": tour_previous, "tour_skip": tour_skip,
            "tour_restart": tour_restart, "advanced_mode": advanced, "beginner_mode": beginner,
            "quick_start": True, "pending_order_message": pending,
            "next_session_filled_order": filled, "human_vs_ai_summary": comparison,
            "strategy_backtest": backtest, "stress_simulation": stress, "report_downloads": downloads,
            "refresh_preserves_replay": refresh_preserved, "sessions_are_isolated": session_isolated,
            "mobile_sidebar_collapses": mobile_nav_closed, "mobile_navigation_works": mobile_nav_works}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8776")
    parser.add_argument("--screenshots", type=Path,
                        default=Path("docs/screenshots/ui-redesign-after"))
    parser.add_argument("--skip-journeys", action="store_true")
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        results = sweep(browser, args.base_url, args.screenshots)
        journey_results = {} if args.skip_journeys else journeys(browser, args.base_url, args.screenshots)
        browser.close()
    overflow = [item for item in results if item["horizontal_overflow"] or item["heading_outside"] or item["sidebar_overlay"]]
    output = {"route_viewport_checks": len(results), "issues": overflow,
              "journeys": journey_results,
              "route_headings": {route: next(item["heading"] for item in results if item["route"] == route)
                                 for route in ROUTES}}
    print(json.dumps(output, indent=2))
    if overflow or any(value is False for value in journey_results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
