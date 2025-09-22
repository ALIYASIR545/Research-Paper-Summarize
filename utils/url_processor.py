"""
URL processing utilities for extracting content from web pages and research paper URLs.
"""

import re
import requests
from bs4 import BeautifulSoup
from typing import Dict, List, Optional, Union
from urllib.parse import urlparse, urljoin
import time


class URLProcessor:
    """Handle web content extraction from URLs including research paper sites."""
    
    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        # Known research paper domains and their specific handling
        self.paper_domains = {
            'arxiv.org': self._extract_arxiv,
            'biorxiv.org': self._extract_biorxiv,
            'pubmed.ncbi.nlm.nih.gov': self._extract_pubmed,
            'scholar.google.com': self._extract_google_scholar,
            'researchgate.net': self._extract_researchgate,
            'ieee.org': self._extract_ieee,
            'acm.org': self._extract_acm,
            'springer.com': self._extract_springer,
            'nature.com': self._extract_nature,
            'sciencedirect.com': self._extract_sciencedirect
        }
    
    def extract_content(self, url: str) -> Dict[str, Union[str, Dict, List]]:
        """
        Extract content from a URL.
        
        Args:
            url: The URL to process
            
        Returns:
            Dict containing extracted content and metadata
        """
        try:
            # Validate URL
            parsed_url = urlparse(url)
            if not parsed_url.netloc:
                return {
                    'success': False,
                    'error': 'Invalid URL format',
                    'content': '',
                    'metadata': {}
                }
            
            # Make request
            response = requests.get(url, headers=self.headers, timeout=self.timeout)
            response.raise_for_status()
            
            # Check if it's a PDF
            content_type = response.headers.get('content-type', '').lower()
            if 'application/pdf' in content_type:
                return self._handle_pdf_url(response, url)
            
            # Parse HTML content
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Try domain-specific extraction first
            domain = parsed_url.netloc.lower()
            for paper_domain, extractor in self.paper_domains.items():
                if paper_domain in domain:
                    try:
                        return extractor(soup, url)
                    except Exception as e:
                        print(f"Domain-specific extraction failed for {paper_domain}: {e}")
                        break
            
            # Fall back to general extraction
            return self._extract_general_content(soup, url)
            
        except requests.exceptions.Timeout:
            return {
                'success': False,
                'error': 'Request timeout',
                'content': '',
                'metadata': {}
            }
        except requests.exceptions.RequestException as e:
            return {
                'success': False,
                'error': f'Request failed: {str(e)}',
                'content': '',
                'metadata': {}
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Unexpected error: {str(e)}',
                'content': '',
                'metadata': {}
            }
    
    def _handle_pdf_url(self, response, url: str) -> Dict:
        """Handle PDF content from URL."""
        try:
            from io import BytesIO
            from .pdf_processor import PDFProcessor
            
            pdf_processor = PDFProcessor()
            pdf_content = BytesIO(response.content)
            result = pdf_processor.extract_text(pdf_content)
            
            return {
                'success': result['success'],
                'content': result['text'],
                'metadata': {
                    'url': url,
                    'content_type': 'pdf',
                    'extraction_method': result['method_used'],
                    'pdf_metadata': result['metadata']
                },
                'citations': self._extract_citations_from_text(result['text'])
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'PDF processing failed: {str(e)}',
                'content': '',
                'metadata': {}
            }
    
    def _extract_general_content(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content using general web scraping methods."""
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside']):
            element.decompose()
        
        # Try to find main content
        content_selectors = [
            'main',
            '.main-content',
            '.content',
            '.article-content',
            '.paper-content',
            '#main-content',
            'article'
        ]
        
        main_content = None
        for selector in content_selectors:
            main_content = soup.select_one(selector)
            if main_content:
                break
        
        if not main_content:
            main_content = soup.find('body')
        
        # Extract text
        text_content = main_content.get_text() if main_content else soup.get_text()
        
        # Clean up text
        text_content = self._clean_text(text_content)
        
        # Extract metadata
        metadata = self._extract_general_metadata(soup, url)
        
        # Extract citations
        citations = self._extract_citations_from_text(text_content)
        
        return {
            'success': bool(text_content.strip()),
            'content': text_content,
            'metadata': metadata,
            'citations': citations
        }
    
    def _extract_arxiv(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from arXiv papers."""
        # Extract title
        title_element = soup.find('h1', class_='title mathjax')
        title = title_element.get_text().replace('Title:', '').strip() if title_element else ''
        
        # Extract authors
        authors_element = soup.find('div', class_='authors')
        authors = []
        if authors_element:
            author_links = authors_element.find_all('a')
            authors = [link.get_text().strip() for link in author_links]
        
        # Extract abstract
        abstract_element = soup.find('blockquote', class_='abstract mathjax')
        abstract = abstract_element.get_text().replace('Abstract:', '').strip() if abstract_element else ''
        
        # Extract full content
        content = f"Title: {title}\n\nAuthors: {', '.join(authors)}\n\nAbstract: {abstract}"
        
        metadata = {
            'url': url,
            'title': title,
            'authors': authors,
            'source': 'arXiv',
            'content_type': 'research_paper'
        }
        
        return {
            'success': bool(content.strip()),
            'content': content,
            'metadata': metadata,
            'citations': self._extract_citations_from_text(content)
        }
    
    def _extract_pubmed(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from PubMed articles."""
        # Extract title
        title_element = soup.find('h1', class_='heading-title')
        title = title_element.get_text().strip() if title_element else ''
        
        # Extract authors
        authors_element = soup.find('div', class_='authors-list')
        authors = []
        if authors_element:
            author_elements = authors_element.find_all('a', class_='full-name')
            authors = [author.get_text().strip() for author in author_elements]
        
        # Extract abstract
        abstract_element = soup.find('div', class_='abstract-content selected')
        abstract = abstract_element.get_text().strip() if abstract_element else ''
        
        content = f"Title: {title}\n\nAuthors: {', '.join(authors)}\n\nAbstract: {abstract}"
        
        metadata = {
            'url': url,
            'title': title,
            'authors': authors,
            'source': 'PubMed',
            'content_type': 'research_paper'
        }
        
        return {
            'success': bool(content.strip()),
            'content': content,
            'metadata': metadata,
            'citations': self._extract_citations_from_text(content)
        }
    
    def _extract_biorxiv(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from bioRxiv papers."""
        return self._extract_general_content(soup, url)
    
    def _extract_google_scholar(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from Google Scholar."""
        return self._extract_general_content(soup, url)
    
    def _extract_researchgate(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from ResearchGate."""
        return self._extract_general_content(soup, url)
    
    def _extract_ieee(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from IEEE papers."""
        return self._extract_general_content(soup, url)
    
    def _extract_acm(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from ACM papers."""
        return self._extract_general_content(soup, url)
    
    def _extract_springer(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from Springer papers."""
        return self._extract_general_content(soup, url)
    
    def _extract_nature(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from Nature papers."""
        return self._extract_general_content(soup, url)
    
    def _extract_sciencedirect(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract content from ScienceDirect papers."""
        return self._extract_general_content(soup, url)
    
    def _extract_general_metadata(self, soup: BeautifulSoup, url: str) -> Dict:
        """Extract general metadata from HTML."""
        metadata = {
            'url': url,
            'title': '',
            'description': '',
            'keywords': [],
            'content_type': 'web_page'
        }
        
        # Extract title
        title_element = soup.find('title')
        if title_element:
            metadata['title'] = title_element.get_text().strip()
        
        # Extract meta description
        desc_element = soup.find('meta', attrs={'name': 'description'})
        if desc_element and desc_element.get('content'):
            metadata['description'] = desc_element.get('content').strip()
        
        # Extract keywords
        keywords_element = soup.find('meta', attrs={'name': 'keywords'})
        if keywords_element and keywords_element.get('content'):
            keywords = keywords_element.get('content').split(',')
            metadata['keywords'] = [kw.strip() for kw in keywords]
        
        return metadata
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,;:!?()-]', ' ', text)
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def _extract_citations_from_text(self, text: str) -> List[str]:
        """Extract potential citations from text."""
        citations = []
        
        # Common citation patterns
        patterns = [
            r'\([^)]*\d{4}[^)]*\)',  # (Author, Year) format
            r'\[[^\]]*\d{4}[^\]]*\]',  # [Author, Year] format
            r'\b[A-Z][a-z]+ et al\.?,? \(\d{4}\)',  # Author et al. (Year)
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            citations.extend(matches)
        
        return list(set(citations))  # Remove duplicates


# Convenience function for direct usage
def extract_url_content(url: str) -> Dict[str, Union[str, Dict, List]]:
    """
    Convenience function to extract content from URL.
    
    Args:
        url: The URL to process
        
    Returns:
        Dict containing extracted content and metadata
    """
    processor = URLProcessor()
    return processor.extract_content(url)