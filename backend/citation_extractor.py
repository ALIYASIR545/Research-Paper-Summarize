"""
Citation extraction and BibTeX generation for research papers.
"""

import re
import json
import csv
import io
from datetime import datetime
from typing import Dict, List, Optional, Union, Tuple
from urllib.parse import urlparse
import bibtexparser
from bibtexparser.bwriter import BibTexWriter
from bibtexparser.bibdatabase import BibDatabase


class CitationExtractor:
    """
    Extract citations from research papers and generate BibTeX entries.
    """
    
    def __init__(self):
        """Initialize the citation extractor."""
        # Common citation patterns
        self.citation_patterns = {
            'apa_parenthetical': r'\(([^)]*(?:19|20)\d{2}[^)]*)\)',
            'apa_narrative': r'([A-Z][a-z]+(?:\s+(?:et\s+al\.?|&\s+[A-Z][a-z]+))?)\s*\(([^)]*(?:19|20)\d{2}[^)]*)\)',
            'ieee_numbered': r'\[(\d+)\]',
            'harvard': r'([A-Z][a-z]+(?:\s+et\s+al\.?)?)\s*\((\d{4}[a-z]?)\)',
            'chicago_author_date': r'([A-Z][a-z]+(?:\s+et\s+al\.?)?)\s+(\d{4}[a-z]?)',
            'vancouver': r'\((\d+)\)',
        }
        
        # Reference section patterns
        self.reference_patterns = [
            r'(?i)(?:^|\n)\s*references?\s*[:\-]?\s*\n',
            r'(?i)(?:^|\n)\s*bibliography\s*[:\-]?\s*\n',
            r'(?i)(?:^|\n)\s*works?\s+cited\s*[:\-]?\s*\n',
            r'(?i)(?:^|\n)\s*literature\s+cited\s*[:\-]?\s*\n'
        ]
        
        # Journal name patterns and abbreviations
        self.journal_patterns = {
            'nature': r'\bnature\b',
            'science': r'\bscience\b',
            'cell': r'\bcell\b',
            'pnas': r'\b(?:pnas|proceedings\s+of\s+the\s+national\s+academy\s+of\s+sciences)\b',
            'jama': r'\bjama\b',
            'nejm': r'\b(?:nejm|new\s+england\s+journal\s+of\s+medicine)\b',
            'lancet': r'\blancet\b',
            'bmj': r'\bbmj\b',
        }
        
        # Common publisher patterns
        self.publisher_patterns = {
            'springer': r'\bspringer\b',
            'elsevier': r'\belsevier\b',
            'wiley': r'\bwiley\b',
            'ieee': r'\bieee\b',
            'acm': r'\bacm\b',
            'oxford': r'\boxford\b',
            'cambridge': r'\bcambridge\b',
            'taylor_francis': r'\btaylor\s*&\s*francis\b',
        }
    
    def extract_citations(self, text: str, metadata: Optional[Dict] = None) -> Dict[str, List[Dict]]:
        """
        Extract citations from research paper text.
        
        Args:
            text: Full text of the research paper
            metadata: Additional metadata about the paper
            
        Returns:
            Dict containing different types of citations found
        """
        result = {
            'in_text_citations': [],
            'reference_list': [],
            'paper_metadata': {},
            'statistics': {}
        }
        
        try:
            # Extract paper metadata first
            result['paper_metadata'] = self._extract_paper_metadata(text, metadata)
            
            # Extract in-text citations
            result['in_text_citations'] = self._extract_in_text_citations(text)
            
            # Extract reference list
            result['reference_list'] = self._extract_reference_list(text)
            
            # Generate statistics
            result['statistics'] = self._generate_citation_statistics(result)
            
        except Exception as e:
            result['error'] = f"Citation extraction failed: {str(e)}"
        
        return result
    
    def _extract_paper_metadata(self, text: str, provided_metadata: Optional[Dict] = None) -> Dict:
        """Extract metadata about the paper itself."""
        metadata = provided_metadata.copy() if provided_metadata else {}
        
        # Extract title if not provided
        if not metadata.get('title'):
            title = self._extract_title(text)
            if title:
                metadata['title'] = title
        
        # Extract authors if not provided
        if not metadata.get('authors'):
            authors = self._extract_authors(text)
            if authors:
                metadata['authors'] = authors
        
        # Extract year
        if not metadata.get('year'):
            year = self._extract_year(text)
            if year:
                metadata['year'] = year
        
        # Extract DOI
        doi = self._extract_doi(text)
        if doi:
            metadata['doi'] = doi
        
        # Extract journal information
        journal_info = self._extract_journal_info(text)
        if journal_info:
            metadata.update(journal_info)
        
        return metadata
    
    def _extract_title(self, text: str) -> Optional[str]:
        """Extract paper title from text."""
        lines = text.split('\n')[:20]  # Look in first 20 lines
        
        for line in lines:
            line = line.strip()
            # Skip very short lines or lines that look like headers/footers
            if len(line) < 10 or len(line) > 200:
                continue
            
            # Skip lines with common non-title patterns
            skip_patterns = [
                r'^\d+$',  # Just numbers
                r'^page\s+\d+',  # Page numbers
                r'^\w+\s*:\s*$',  # Single word followed by colon
                r'^\d+\.\s',  # Numbered sections
                r'^abstract\b',  # Abstract header
                r'^introduction\b',  # Section headers
            ]
            
            if any(re.search(pattern, line, re.IGNORECASE) for pattern in skip_patterns):
                continue
            
            # If line looks like a title (no ending punctuation, proper capitalization)
            if (not line.endswith('.') and 
                not line.endswith(',') and 
                len(line.split()) > 3 and
                any(c.isupper() for c in line)):
                return line
        
        return None
    
    def _extract_authors(self, text: str) -> List[str]:
        """Extract author names from text."""
        authors = []
        
        # Look for author patterns in first part of text
        first_part = text[:2000]
        
        # Common author line patterns
        author_patterns = [
            r'(?:by|authors?:?)\s*([A-Z][a-z]+(?:\s+[A-Z]\.?\s*)*[A-Z][a-z]+(?:\s*,\s*[A-Z][a-z]+(?:\s+[A-Z]\.?\s*)*[A-Z][a-z]+)*)',
            r'^([A-Z][a-z]+(?:\s+[A-Z]\.\s*)*[A-Z][a-z]+(?:\s*,\s*[A-Z][a-z]+(?:\s+[A-Z]\.\s*)*[A-Z][a-z]+)*)$',
        ]
        
        for pattern in author_patterns:
            matches = re.findall(pattern, first_part, re.MULTILINE)
            for match in matches:
                # Split by comma and clean up
                author_list = [name.strip() for name in match.split(',')]
                authors.extend([name for name in author_list if name and len(name) > 3])
        
        return authors[:10]  # Limit to reasonable number
    
    def _extract_year(self, text: str) -> Optional[str]:
        """Extract publication year from text."""
        # Look for 4-digit years in first part of text
        first_part = text[:1000]
        
        # Find years in reasonable range
        year_matches = re.findall(r'\b(19[7-9]\d|20[0-2]\d)\b', first_part)
        
        if year_matches:
            # Return the most recent year found
            return str(max(int(year) for year in year_matches))
        
        return None
    
    def _extract_doi(self, text: str) -> Optional[str]:
        """Extract DOI from text."""
        doi_pattern = r'(?:doi|DOI)[:.]?\s*(10\.\d{4,}/[^\s]+)'
        matches = re.findall(doi_pattern, text)
        
        if matches:
            return matches[0]
        
        return None
    
    def _extract_journal_info(self, text: str) -> Dict:
        """Extract journal information from text."""
        journal_info = {}
        
        # Look for journal names
        for journal, pattern in self.journal_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                journal_info['journal'] = journal
                break
        
        # Look for volume/issue patterns
        volume_pattern = r'\bvol(?:ume)?\.?\s*(\d+)'
        volume_match = re.search(volume_pattern, text, re.IGNORECASE)
        if volume_match:
            journal_info['volume'] = volume_match.group(1)
        
        issue_pattern = r'\b(?:no|issue|number)\.?\s*(\d+)'
        issue_match = re.search(issue_pattern, text, re.IGNORECASE)
        if issue_match:
            journal_info['issue'] = issue_match.group(1)
        
        # Look for page numbers
        pages_pattern = r'\bpp?\.?\s*(\d+(?:-\d+)?)'
        pages_match = re.search(pages_pattern, text, re.IGNORECASE)
        if pages_match:
            journal_info['pages'] = pages_match.group(1)
        
        return journal_info
    
    def _extract_in_text_citations(self, text: str) -> List[Dict]:
        """Extract in-text citations."""
        citations = []
        
        for citation_type, pattern in self.citation_patterns.items():
            matches = re.finditer(pattern, text)
            
            for match in matches:
                citation = {
                    'type': citation_type,
                    'raw_text': match.group(0),
                    'position': match.start(),
                    'content': match.groups()
                }
                
                # Parse specific citation types
                if citation_type in ['apa_parenthetical', 'apa_narrative']:
                    citation['parsed'] = self._parse_apa_citation(match.groups())
                elif citation_type == 'ieee_numbered':
                    citation['parsed'] = {'reference_number': match.group(1)}
                elif citation_type == 'harvard':
                    citation['parsed'] = {'author': match.group(1), 'year': match.group(2)}
                
                citations.append(citation)
        
        return citations
    
    def _parse_apa_citation(self, groups: Tuple) -> Dict:
        """Parse APA citation format."""
        parsed = {}
        
        if len(groups) == 1:
            # Parenthetical citation
            content = groups[0]
            
            # Extract year
            year_match = re.search(r'\b(\d{4}[a-z]?)\b', content)
            if year_match:
                parsed['year'] = year_match.group(1)
            
            # Extract author (everything before the year)
            if year_match:
                author_part = content[:year_match.start()].strip(' ,;&')
                if author_part:
                    parsed['author'] = author_part
        
        elif len(groups) == 2:
            # Narrative citation
            parsed['author'] = groups[0]
            parsed['year'] = groups[1]
        
        return parsed
    
    def _extract_reference_list(self, text: str) -> List[Dict]:
        """Extract references from the reference section."""
        references = []
        
        # Find reference section
        ref_section_start = None
        for pattern in self.reference_patterns:
            match = re.search(pattern, text)
            if match:
                ref_section_start = match.end()
                break
        
        if not ref_section_start:
            return references
        
        # Extract reference section text
        ref_section = text[ref_section_start:]
        
        # Split into individual references
        # References usually start with numbers or are separated by blank lines
        ref_lines = ref_section.split('\n')
        
        current_ref = []
        ref_number = 1
        
        for line in ref_lines[:200]:  # Limit to reasonable number of lines
            line = line.strip()
            
            # Skip empty lines
            if not line:
                if current_ref:
                    # End of current reference
                    ref_text = ' '.join(current_ref)
                    parsed_ref = self._parse_reference(ref_text, ref_number)
                    if parsed_ref:
                        references.append(parsed_ref)
                    current_ref = []
                    ref_number += 1
                continue
            
            # Check if this starts a new numbered reference
            numbered_ref_match = re.match(r'^(\d+)\.?\s+(.+)', line)
            if numbered_ref_match:
                # Save previous reference
                if current_ref:
                    ref_text = ' '.join(current_ref)
                    parsed_ref = self._parse_reference(ref_text, ref_number)
                    if parsed_ref:
                        references.append(parsed_ref)
                
                # Start new reference
                ref_number = int(numbered_ref_match.group(1))
                current_ref = [numbered_ref_match.group(2)]
            else:
                # Continuation of current reference
                current_ref.append(line)
        
        # Don't forget the last reference
        if current_ref:
            ref_text = ' '.join(current_ref)
            parsed_ref = self._parse_reference(ref_text, ref_number)
            if parsed_ref:
                references.append(parsed_ref)
        
        return references
    
    def _parse_reference(self, ref_text: str, ref_number: int) -> Optional[Dict]:
        """Parse a single reference entry."""
        if len(ref_text.strip()) < 20:  # Too short to be a valid reference
            return None
        
        reference = {
            'number': ref_number,
            'raw_text': ref_text,
            'title': '',
            'authors': [],
            'year': '',
            'journal': '',
            'volume': '',
            'issue': '',
            'pages': '',
            'doi': '',
            'url': '',
            'publisher': ''
        }
        
        # Extract DOI
        doi_match = re.search(r'(?:doi|DOI)[:.]?\s*(10\.\d{4,}/[^\s,]+)', ref_text)
        if doi_match:
            reference['doi'] = doi_match.group(1)
        
        # Extract URL
        url_match = re.search(r'https?://[^\s,]+', ref_text)
        if url_match:
            reference['url'] = url_match.group(0)
        
        # Extract year
        year_match = re.search(r'\b(19[7-9]\d|20[0-2]\d)\b', ref_text)
        if year_match:
            reference['year'] = year_match.group(1)
        
        # Extract title (often in quotes or italics)
        title_patterns = [
            r'"([^"]+)"',  # Quoted title
            r'['']([^'']+)['']',  # Smart quoted title
            r'\*([^*]+)\*',  # Italicized title (markdown)
        ]
        
        for pattern in title_patterns:
            title_match = re.search(pattern, ref_text)
            if title_match:
                reference['title'] = title_match.group(1).strip()
                break
        
        # If no title found in quotes, try to extract from context
        if not reference['title']:
            # Title is often after authors and before journal
            parts = ref_text.split('.')
            if len(parts) > 2:
                # Second part is often the title
                potential_title = parts[1].strip()
                if len(potential_title) > 10 and not re.match(r'^\d+', potential_title):
                    reference['title'] = potential_title
        
        # Extract journal name
        for journal, pattern in self.journal_patterns.items():
            if re.search(pattern, ref_text, re.IGNORECASE):
                reference['journal'] = journal
                break
        
        # Extract volume, issue, pages
        vol_issue_pages_pattern = r'\b(\d+)(?:\((\d+)\))?[:, ]+(\d+(?:-\d+)?)'
        vol_match = re.search(vol_issue_pages_pattern, ref_text)
        if vol_match:
            reference['volume'] = vol_match.group(1)
            if vol_match.group(2):
                reference['issue'] = vol_match.group(2)
            reference['pages'] = vol_match.group(3)
        
        # Extract authors (typically at the beginning)
        # This is a simplified extraction - real citation parsing is complex
        first_part = ref_text.split('.')[0] if '.' in ref_text else ref_text[:100]
        author_patterns = [
            r'([A-Z][a-z]+,?\s+[A-Z]\.?(?:\s*[A-Z]\.?)*)',  # Last, F.M. format
            r'([A-Z]\.?\s*[A-Z]\.?\s*[A-Z][a-z]+)',  # F.M. Last format
        ]
        
        for pattern in author_patterns:
            author_matches = re.findall(pattern, first_part)
            reference['authors'].extend(author_matches[:5])  # Limit authors
        
        return reference
    
    def _generate_citation_statistics(self, citation_data: Dict) -> Dict:
        """Generate statistics about the citations found."""
        stats = {
            'total_in_text_citations': len(citation_data.get('in_text_citations', [])),
            'total_references': len(citation_data.get('reference_list', [])),
            'citation_types': {},
            'years_cited': [],
            'has_doi': 0,
            'has_url': 0
        }
        
        # Count citation types
        for citation in citation_data.get('in_text_citations', []):
            citation_type = citation.get('type', 'unknown')
            stats['citation_types'][citation_type] = stats['citation_types'].get(citation_type, 0) + 1
        
        # Analyze references
        for ref in citation_data.get('reference_list', []):
            if ref.get('doi'):
                stats['has_doi'] += 1
            if ref.get('url'):
                stats['has_url'] += 1
            if ref.get('year'):
                stats['years_cited'].append(ref['year'])
        
        # Year statistics
        if stats['years_cited']:
            stats['year_range'] = f"{min(stats['years_cited'])}-{max(stats['years_cited'])}"
            stats['most_recent_year'] = max(stats['years_cited'])
            stats['oldest_year'] = min(stats['years_cited'])
        
        return stats
    
    def generate_bibtex(self, citation_data: Dict, paper_metadata: Optional[Dict] = None) -> str:
        """
        Generate BibTeX entries for the paper and its references.
        
        Args:
            citation_data: Citation data from extract_citations
            paper_metadata: Additional metadata about the paper
            
        Returns:
            BibTeX formatted string
        """
        db = BibDatabase()
        entries = []
        
        # Add entry for the paper itself if metadata is provided
        if paper_metadata or citation_data.get('paper_metadata'):
            paper_data = {**(paper_metadata or {}), **citation_data.get('paper_metadata', {})}
            paper_entry = self._create_bibtex_entry(paper_data, 'article', 'current_paper')
            if paper_entry:
                entries.append(paper_entry)
        
        # Add entries for each reference
        for i, ref in enumerate(citation_data.get('reference_list', [])):
            entry_id = f"ref_{i+1}" if ref.get('number') else f"reference_{i+1}"
            entry_type = self._determine_entry_type(ref)
            
            bibtex_entry = self._create_bibtex_entry(ref, entry_type, entry_id)
            if bibtex_entry:
                entries.append(bibtex_entry)
        
        db.entries = entries
        
        writer = BibTexWriter()
        writer.indent = '  '
        return writer.write(db)
    
    def _create_bibtex_entry(self, data: Dict, entry_type: str, entry_id: str) -> Optional[Dict]:
        """Create a BibTeX entry from reference data."""
        if not data:
            return None
        
        entry = {
            'ENTRYTYPE': entry_type,
            'ID': entry_id
        }
        
        # Map common fields
        field_mapping = {
            'title': 'title',
            'year': 'year', 
            'journal': 'journal',
            'volume': 'volume',
            'issue': 'number',
            'pages': 'pages',
            'doi': 'doi',
            'url': 'url',
            'publisher': 'publisher'
        }
        
        for data_key, bibtex_key in field_mapping.items():
            if data.get(data_key):
                entry[bibtex_key] = str(data[data_key])
        
        # Handle authors
        authors = data.get('authors', [])
        if isinstance(authors, list) and authors:
            entry['author'] = ' and '.join(authors)
        elif isinstance(authors, str):
            entry['author'] = authors
        
        # Add required fields if missing
        if not entry.get('title'):
            entry['title'] = data.get('raw_text', 'Unknown Title')[:100]
        
        if not entry.get('year'):
            entry['year'] = str(datetime.now().year)
        
        return entry
    
    def _determine_entry_type(self, reference: Dict) -> str:
        """Determine the BibTeX entry type based on reference content."""
        raw_text = reference.get('raw_text', '').lower()
        
        if reference.get('journal') or 'journal' in raw_text:
            return 'article'
        elif any(word in raw_text for word in ['conference', 'proceedings', 'proc.']):
            return 'inproceedings'
        elif any(word in raw_text for word in ['book', 'edition', 'publisher']):
            return 'book'
        elif 'thesis' in raw_text or 'dissertation' in raw_text:
            return 'phdthesis'
        elif reference.get('url') or 'http' in raw_text:
            return 'misc'
        else:
            return 'article'  # Default to article
    
    def export_citations(self, citation_data: Dict, format_type: str = 'bibtex') -> str:
        """
        Export citations in various formats.
        
        Args:
            citation_data: Citation data from extract_citations
            format_type: Export format ('bibtex', 'json', 'csv')
            
        Returns:
            Formatted citation string
        """
        if format_type == 'bibtex':
            return self.generate_bibtex(citation_data)
        elif format_type == 'json':
            return json.dumps(citation_data, indent=2, default=str)
        elif format_type == 'csv':
            return self._export_csv(citation_data)
        else:
            raise ValueError(f"Unsupported format: {format_type}")
    
    def _export_csv(self, citation_data: Dict) -> str:
        """Export citations as CSV."""
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow(['Number', 'Title', 'Authors', 'Year', 'Journal', 'DOI', 'URL'])
        
        # Write references
        for ref in citation_data.get('reference_list', []):
            authors = ', '.join(ref.get('authors', [])) if isinstance(ref.get('authors'), list) else ref.get('authors', '')
            writer.writerow([
                ref.get('number', ''),
                ref.get('title', ''),
                authors,
                ref.get('year', ''),
                ref.get('journal', ''),
                ref.get('doi', ''),
                ref.get('url', '')
            ])
        
        return output.getvalue()


# Convenience functions for direct usage
def extract_paper_citations(text: str, metadata: Optional[Dict] = None) -> Dict:
    """
    Convenience function to extract citations from research paper text.
    
    Args:
        text: Research paper text
        metadata: Optional paper metadata
        
    Returns:
        Dict containing extracted citations
    """
    extractor = CitationExtractor()
    return extractor.extract_citations(text, metadata)


def generate_paper_bibtex(citation_data: Dict, paper_metadata: Optional[Dict] = None) -> str:
    """
    Convenience function to generate BibTeX from citation data.
    
    Args:
        citation_data: Citation data from extract_citations
        paper_metadata: Optional paper metadata
        
    Returns:
        BibTeX formatted string
    """
    extractor = CitationExtractor()
    return extractor.generate_bibtex(citation_data, paper_metadata)