from pathlib import Path
from .config import USER_AGENT, REQUEST_TIMEOUT, PLAYWRIGHT_TIMEOUT
from .utils import clean_text


def requests_fetch(url):
    try:
        import requests
    except ImportError:
        return {
            "success": False, "status_code": None, "final_url": url,
            "html": "", "text": "", "error": "requests is not installed"
        }

    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    try:
        r = requests.get(
            url, headers=headers, timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
        )
        return {
            "success": True,
            "status_code": r.status_code,
            "final_url": r.url,
            "html": r.text or "",
            "text": "",
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False, "status_code": None, "final_url": url,
            "html": "", "text": "", "error": str(exc)
        }


def playwright_fetch(url, screenshot_path):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return {
            "success": False, "status_code": None, "final_url": url,
            "html": "", "text": "", "screenshot": None,
            "error": "Playwright not installed. Run: pip install playwright && playwright install chromium"
        }

    screenshot_path = str(Path(screenshot_path))

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=USER_AGENT,
                viewport={"width": 1440, "height": 1000},
                locale="en-US",
                timezone_id="Asia/Kolkata",
            )
            page = context.new_page()

            response = page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=PLAYWRIGHT_TIMEOUT,
            )

            try:
                page.wait_for_load_state("networkidle", timeout=10000)
            except Exception:
                pass

            page.wait_for_timeout(2500)

            final_url = page.url
            status_code = response.status if response is not None else 200

            try:
                page.screenshot(path=screenshot_path, full_page=True)
            except Exception:
                screenshot_path = None

            html = page.content()

            try:
                text = page.locator("body").inner_text(timeout=5000)
            except Exception:
                text = ""

            browser.close()

            return {
                "success": True,
                "status_code": status_code,
                "final_url": final_url,
                "html": html,
                "text": text,
                "screenshot": screenshot_path,
                "error": None,
            }
    except Exception as exc:
        return {
            "success": False, "status_code": None, "final_url": url,
            "html": "", "text": "", "screenshot": None,
            "error": str(exc)
        }
