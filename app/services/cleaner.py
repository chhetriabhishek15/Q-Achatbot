"""Text cleaning service using docling."""

import logging
import tempfile
import os
from typing import List, Dict, Any, Optional
from pathlib import Path
from docling.document_converter import DocumentConverter

logger = logging.getLogger(__name__)


class CleanerService:
    """Service for cleaning and normalizing text content using docling."""

    def __init__(self):
        """Initialize the cleaner service."""
        # Initialize docling converter with default options
        # DocumentConverter will auto-detect HTML format
        self.converter = DocumentConverter()

    def convert_html_to_docling_document(self, html_content: str, url: str = ""):
        """
        Convert HTML content to DoclingDocument.

        Args:
            html_content: Raw HTML content
            url: Source URL for the content (for logging)

        Returns:
            DoclingDocument object or None if conversion fails
        """
        # docling's DocumentConverter.convert() expects a file path, not a string
        # We need to write the HTML to a temporary file first
        temp_file = None
        try:
            # Create a temporary HTML file
            with tempfile.NamedTemporaryFile(
                mode='w', 
                suffix='.html', 
                delete=False, 
                encoding='utf-8'
            ) as f:
                f.write(html_content)
                temp_file = f.name
            
            # Convert using the file path
            conversion_result = self.converter.convert(temp_file)
            docling_document = conversion_result.document

            logger.info(f"Converted HTML to DoclingDocument from {url}")
            return docling_document

        except Exception as e:
            logger.warning(
                f"Error converting HTML with docling for {url}: {str(e)}. "
                "Will skip this page."
            )
            return None
        finally:
            # Clean up temporary file
            if temp_file and os.path.exists(temp_file):
                try:
                    os.unlink(temp_file)
                except Exception as cleanup_error:
                    logger.debug(f"Failed to cleanup temp file {temp_file}: {cleanup_error}")

    def clean_pages_to_documents(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert pages to DoclingDocument objects.

        Args:
            pages: List of page dictionaries with 'html' and 'url' keys

        Returns:
            List of page dictionaries with added 'docling_document' key
        """
        processed_pages = []

        for page in pages:
            html_content = page.get("html", "")
            url = page.get("url", "")

            docling_document = self.convert_html_to_docling_document(html_content, url)

            processed_page = {
                **page,
                "docling_document": docling_document,
            }
            processed_pages.append(processed_page)

        logger.info(f"Processed {len(processed_pages)} pages to DoclingDocuments")
        return processed_pages

    def _basic_html_clean(self, html_content: str) -> str:
        """
        Basic HTML cleaning fallback.

        Args:
            html_content: Raw HTML content

        Returns:
            Basic cleaned text
        """
        import re
        from html import unescape

        # Remove script and style elements
        html_content = re.sub(
            r"<script[^>]*>.*?</script>", "", html_content, flags=re.DOTALL | re.IGNORECASE
        )
        html_content = re.sub(
            r"<style[^>]*>.*?</style>", "", html_content, flags=re.DOTALL | re.IGNORECASE
        )

        # Remove HTML tags but preserve structure
        html_content = re.sub(r"<br\s*/?>", "\n", html_content, flags=re.IGNORECASE)
        html_content = re.sub(r"</p>", "\n\n", html_content, flags=re.IGNORECASE)
        html_content = re.sub(r"</div>", "\n", html_content, flags=re.IGNORECASE)
        html_content = re.sub(r"</h[1-6]>", "\n\n", html_content, flags=re.IGNORECASE)

        # Remove all remaining HTML tags
        html_content = re.sub(r"<[^>]+>", "", html_content)

        # Decode HTML entities
        text = unescape(html_content)

        # Clean up whitespace
        text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)  # Multiple newlines to double
        text = re.sub(r"[ \t]+", " ", text)  # Multiple spaces to single
        text = text.strip()

        return text

