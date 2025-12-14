"""Website crawling service using crawl4ai."""

import logging
import asyncio
import sys
import platform
from typing import List, Dict, Any, Optional
from crawl4ai import AsyncWebCrawler

logger = logging.getLogger(__name__)

# Ensure proper event loop policy for Windows Python 3.13+
if platform.system() == "Windows" and sys.version_info >= (3, 13):
    try:
        loop = asyncio.get_event_loop()
        if not isinstance(loop, asyncio.ProactorEventLoop):
            asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    except RuntimeError:
        # No event loop running, set policy for future loops
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


class CrawlerService:
    """Service for crawling websites and extracting content."""

    def __init__(self, max_depth: int = 2, timeout: int = 30, max_pages: int = 100):
        """
        Initialize the crawler service.

        Args:
            max_depth: Maximum depth to crawl
            timeout: Timeout in seconds for each page
            max_pages: Maximum number of pages to crawl
        """
        self.max_depth = max_depth
        self.timeout = timeout
        self.max_pages = max_pages
        self.crawled_urls: set = set()
        self.crawled_pages: List[Dict[str, Any]] = []

    async def crawl_url(
        self, url: str, max_depth: Optional[int] = None, max_pages: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Crawl a website starting from the given URL.

        Args:
            url: Starting URL to crawl
            max_depth: Maximum depth to crawl (overrides instance default)
            max_pages: Maximum number of pages to crawl (overrides instance default)

        Returns:
            List of dictionaries containing page data with keys: url, html, markdown, text
        """
        depth = max_depth or self.max_depth
        pages_limit = max_pages or self.max_pages

        self.crawled_urls.clear()
        self.crawled_pages.clear()

        # Fix for Windows Python 3.13: Ensure we're using ProactorEventLoop
        if platform.system() == "Windows" and sys.version_info >= (3, 13):
            try:
                loop = asyncio.get_running_loop()
                # If current loop is not ProactorEventLoop, we need to run in a new loop
                if not isinstance(loop, asyncio.ProactorEventLoop):
                    # Run in a new thread with ProactorEventLoop
                    import concurrent.futures
                    
                    def run_in_new_loop():
                        policy = asyncio.WindowsProactorEventLoopPolicy()
                        asyncio.set_event_loop_policy(policy)
                        new_loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(new_loop)
                        try:
                            return new_loop.run_until_complete(self._crawl_impl(url, depth, pages_limit))
                        finally:
                            new_loop.close()
                    
                    # Use run_in_executor to run in a thread pool
                    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    try:
                        result = await loop.run_in_executor(
                            executor, run_in_new_loop
                        )
                        return result
                    finally:
                        executor.shutdown(wait=False)
            except RuntimeError:
                # No running loop, create new one with correct policy
                policy = asyncio.WindowsProactorEventLoopPolicy()
                asyncio.set_event_loop_policy(policy)
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    return loop.run_until_complete(self._crawl_impl(url, depth, pages_limit))
                finally:
                    loop.close()

        # Normal execution path
        return await self._crawl_impl(url, depth, pages_limit)

    async def _crawl_impl(
        self, url: str, depth: int, pages_limit: int
    ) -> List[Dict[str, Any]]:
        """
        Internal implementation of crawling.

        Args:
            url: Starting URL to crawl
            depth: Maximum depth to crawl
            pages_limit: Maximum number of pages to crawl

        Returns:
            List of dictionaries containing page data
        """
        try:
            # Use AsyncWebCrawler - simple initialization per crawl4ai docs
            async with AsyncWebCrawler() as crawler:
                # Crawl the main URL first
                logger.info(f"Crawling URL: {url}")
                result = await crawler.arun(url=url)

                if result.success and result.html:
                    page_data = {
                        "url": url,
                        "html": result.html,
                        "markdown": result.markdown or "",
                        "text": result.cleaned_html or result.html,
                    }
                    self.crawled_pages.append(page_data)
                    self.crawled_urls.add(url)

                    # Extract links for further crawling if depth > 0
                    if depth > 0 and len(self.crawled_pages) < pages_limit:
                        await self._crawl_links(
                            crawler, url, depth - 1, pages_limit
                        )

                logger.info(
                    f"Crawled {len(self.crawled_pages)} pages from {url}"
                )

        except Exception as e:
            logger.error(f"Error crawling {url}: {str(e)}")
            raise

        return self.crawled_pages

    async def _crawl_links(
        self,
        crawler: AsyncWebCrawler,
        base_url: str,
        remaining_depth: int,
        pages_limit: int,
    ) -> None:
        """
        Recursively crawl links from the base URL.

        Args:
            crawler: AsyncWebCrawler instance
            base_url: Base URL to extract links from
            remaining_depth: Remaining depth to crawl
            pages_limit: Maximum number of pages to crawl
        """
        if remaining_depth <= 0 or len(self.crawled_pages) >= pages_limit:
            return

        # Get links from the last crawled page
        if not self.crawled_pages:
            return

        last_page = self.crawled_pages[-1]
        html = last_page.get("html", "")

        # Extract links from HTML (simple approach)
        # In a production system, you'd use a proper HTML parser
        import re
        from urllib.parse import urljoin, urlparse

        link_pattern = re.compile(r'href=["\']([^"\']+)["\']', re.IGNORECASE)
        links = link_pattern.findall(html)

        base_domain = urlparse(base_url).netloc

        for link in links:
            if len(self.crawled_pages) >= pages_limit:
                break

            # Convert relative URLs to absolute
            absolute_link = urljoin(base_url, link)
            parsed_link = urlparse(absolute_link)

            # Only crawl links from the same domain
            if (
                parsed_link.netloc == base_domain
                and absolute_link not in self.crawled_urls
                and parsed_link.scheme in ["http", "https"]
            ):
                try:
                    logger.info(f"Crawling linked page: {absolute_link}")
                    result = await crawler.arun(url=absolute_link)

                    if result.success and result.html:
                        page_data = {
                            "url": absolute_link,
                            "html": result.html,
                            "markdown": result.markdown or "",
                            "text": result.cleaned_html or result.html,
                        }
                        self.crawled_pages.append(page_data)
                        self.crawled_urls.add(absolute_link)

                        # Recursively crawl links from this page
                        if remaining_depth > 1:
                            await self._crawl_links(
                                crawler,
                                absolute_link,
                                remaining_depth - 1,
                                pages_limit,
                            )

                except Exception as e:
                    logger.warning(f"Failed to crawl {absolute_link}: {str(e)}")
                    continue

