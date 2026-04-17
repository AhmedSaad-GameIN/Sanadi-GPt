"""
Web scraper using Playwright so it handles JS-rendered pages
(e.g. https://www.vision2030.gov.sa/en).

Usage:
    documents = await scrape_url("https://www.vision2030.gov.sa/en", max_pages=5)
"""

import asyncio
import logging
import re
from urllib.parse import urlparse

from llama_index.core.schema import Document

logger = logging.getLogger(__name__)

# Tags whose text we drop — navigation chrome, boilerplate, etc.
# Note: use double quotes inside the selector so it's safe to embed in a JS single-quoted string
_STRIP_SELECTORS = 'nav, footer, header, script, style, noscript, iframe, [aria-hidden="true"]'

# Minimum characters for a page to be worth indexing
_MIN_CONTENT_LENGTH = 150

# Injected before page JS runs — hides common headless-browser fingerprints
_STEALTH_SCRIPT = """
Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
Object.defineProperty(navigator, 'plugins', { get: () => [1, 2, 3] });
Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });
window.chrome = { runtime: {} };
"""


async def scrape_url(url: str, max_pages: int = 1) -> list[Document]:
    """
    Scrape *url* (and up to *max_pages* same-domain links) with Playwright.
    Returns a list of LlamaIndex Documents, one per page.
    """
    from playwright.async_api import async_playwright

    documents: list[Document] = []
    visited: set[str] = set()
    queue: list[str] = [_normalise(url)]
    base_domain = urlparse(url).netloc

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
            ],
        )
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="en-US",
            viewport={"width": 1280, "height": 800},
            extra_http_headers={
                "Accept-Language": "en-US,en;q=0.9",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
        )
        # Hide headless fingerprints before any page script runs
        await context.add_init_script(_STEALTH_SCRIPT)
        page = await context.new_page()

        while queue and len(visited) < max_pages:
            current_url = queue.pop(0)
            if current_url in visited:
                continue
            visited.add(current_url)

            try:
                logger.info("Scraping %s", current_url)

                # Use "load" (not "networkidle") — many modern sites keep background
                # requests open indefinitely, which makes networkidle never fire.
                await page.goto(current_url, wait_until="load", timeout=45_000)

                # Extra wait for JS-heavy SPAs to finish rendering
                await asyncio.sleep(2)

                # Scroll to bottom to trigger lazy-loaded content
                await page.evaluate(
                    "window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' })"
                )
                await asyncio.sleep(1)

                # Extract text — strip boilerplate elements first
                text = await page.evaluate(
                    f"""() => {{
                        document.querySelectorAll('{_STRIP_SELECTORS}')
                            .forEach(el => el.remove());
                        return document.body ? document.body.innerText : '';
                    }}"""
                )
                text = _clean_text(text)
                logger.info("  → extracted %d chars", len(text))

                if len(text) >= _MIN_CONTENT_LENGTH:
                    title = await page.title()
                    documents.append(
                        Document(
                            text=text,
                            metadata={
                                "source": current_url,
                                "title": title,
                                "type": "web",
                            },
                        )
                    )
                    logger.info("  → saved as '%s'", title)
                else:
                    logger.warning(
                        "  → skipped '%s' (only %d chars after cleaning)", current_url, len(text)
                    )

                # Discover same-domain links for multi-page crawling
                if len(visited) < max_pages:
                    hrefs: list[str] = await page.eval_on_selector_all(
                        "a[href]", "els => els.map(e => e.href)"
                    )
                    for href in hrefs:
                        normalised = _normalise(href)
                        if (
                            urlparse(normalised).netloc == base_domain
                            and normalised not in visited
                            and normalised not in queue
                            # Skip obvious non-content URLs
                            and not _is_asset_url(normalised)
                        ):
                            queue.append(normalised)

            except Exception as exc:
                logger.error("Failed to scrape %s: %s", current_url, exc)

        await browser.close()

    logger.info("Scraping done — %d page(s) collected from %s", len(documents), url)
    return documents


def _normalise(url: str) -> str:
    """Strip fragments and trailing slashes for deduplication."""
    parsed = urlparse(url)
    clean = parsed._replace(fragment="")
    return clean.geturl().rstrip("/")


def _is_asset_url(url: str) -> bool:
    """Skip links that are clearly not HTML pages."""
    lower = url.lower()
    return any(lower.endswith(ext) for ext in (
        ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg",
        ".zip", ".mp4", ".mp3", ".css", ".js",
    ))


def _clean_text(text: str) -> str:
    """Collapse excessive whitespace."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()
