"""
Text processing utilities for preprocessing and cleaning research paper content.
"""

import re
import string
from typing import Dict, List, Tuple, Optional
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.chunk import ne_chunk
from nltk.tag import pos_tag


class TextProcessor:
    """Handle text preprocessing, cleaning, and analysis for research papers."""
    
    def __init__(self):
        self.stemmer = PorterStemmer()
        self._download_nltk_data()
        
        # Research paper section patterns
        self.section_patterns = {
            'abstract': r'(?i)(?:^|\n)\s*(?:abstract|summary)\s*[:\-]?\s*\n',
            'introduction': r'(?i)(?:^|\n)\s*(?:1\.?\s*)?introduction\s*[:\-]?\s*\n',
            'methodology': r'(?i)(?:^|\n)\s*(?:\d+\.?\s*)?(?:methodology|methods?|approach)\s*[:\-]?\s*\n',
            'results': r'(?i)(?:^|\n)\s*(?:\d+\.?\s*)?(?:results?|findings?)\s*[:\-]?\s*\n',
            'discussion': r'(?i)(?:^|\n)\s*(?:\d+\.?\s*)?discussion\s*[:\-]?\s*\n',
            'conclusion': r'(?i)(?:^|\n)\s*(?:\d+\.?\s*)?(?:conclusion|conclusions?)\s*[:\-]?\s*\n',
            'references': r'(?i)(?:^|\n)\s*(?:references?|bibliography|works? cited)\s*[:\-]?\s*\n',
            'acknowledgments': r'(?i)(?:^|\n)\s*(?:acknowledgments?|acknowledgements?)\s*[:\-]?\s*\n'
        }
        
        # Common research paper noise patterns to remove
        self.noise_patterns = [
            r'\bPage \d+\b',  # Page numbers
            r'\bFigure \d+[\.:].*?\n',  # Figure captions
            r'\bTable \d+[\.:].*?\n',  # Table captions
            r'\b(?:doi|DOI)[:.]?\s*[\w\./\-]+',  # DOI numbers
            r'\b(?:https?|ftp)://[^\s]+',  # URLs
            r'\b\d{4}\s*©.*?\n',  # Copyright notices
            r'\bReceived:.*?\n',  # Submission dates
            r'\bAccepted:.*?\n',  # Acceptance dates
            r'\bPublished:.*?\n',  # Publication dates
        ]
    
    def _download_nltk_data(self):
        """Download required NLTK data."""
        required_data = ['punkt', 'stopwords', 'averaged_perceptron_tagger', 'maxent_ne_chunker', 'words']
        for data in required_data:
            try:
                nltk.data.find(f'tokenizers/{data}')
            except LookupError:
                try:
                    nltk.download(data, quiet=True)
                except:
                    pass  # Continue if download fails
    
    def preprocess_text(self, text: str) -> Dict[str, str]:
        """
        Preprocess research paper text by cleaning and structuring it.
        
        Args:
            text: Raw text content
            
        Returns:
            Dict containing processed text and metadata
        """
        # Basic cleaning
        cleaned_text = self._clean_text(text)
        
        # Remove research paper specific noise
        denoised_text = self._remove_noise(cleaned_text)
        
        # Extract and organize sections
        sections = self._extract_sections(denoised_text)
        
        # Extract key information
        key_info = self._extract_key_information(denoised_text)
        
        return {
            'original_text': text,
            'cleaned_text': denoised_text,
            'sections': sections,
            'key_information': key_info,
            'word_count': len(denoised_text.split()),
            'sentence_count': len(sent_tokenize(denoised_text))
        }
    
    def _clean_text(self, text: str) -> str:
        """Basic text cleaning."""
        # Replace multiple spaces/tabs with single space
        text = re.sub(r'[\s\t]+', ' ', text)
        
        # Replace multiple newlines with double newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # Remove trailing/leading whitespace from lines
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        # Remove excessive punctuation
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[-]{3,}', '---', text)
        
        return text.strip()
    
    def _remove_noise(self, text: str) -> str:
        """Remove research paper specific noise."""
        for pattern in self.noise_patterns:
            text = re.sub(pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)
        
        # Remove excessive whitespace after noise removal
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        return text.strip()
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """Extract different sections from research paper."""
        sections = {}
        
        # Find section boundaries
        section_positions = {}
        for section_name, pattern in self.section_patterns.items():
            matches = list(re.finditer(pattern, text))
            if matches:
                section_positions[section_name] = matches[0].start()
        
        # Sort sections by position
        sorted_sections = sorted(section_positions.items(), key=lambda x: x[1])
        
        # Extract content between sections
        for i, (section_name, start_pos) in enumerate(sorted_sections):
            if i < len(sorted_sections) - 1:
                next_pos = sorted_sections[i + 1][1]
                section_content = text[start_pos:next_pos]
            else:
                section_content = text[start_pos:]
            
            # Clean section content
            # Remove section header
            section_content = re.sub(self.section_patterns[section_name], '', section_content, count=1, flags=re.IGNORECASE)
            sections[section_name] = section_content.strip()
        
        # If no sections found, try to identify abstract at the beginning
        if not sections and len(text) > 100:
            lines = text.split('\n')
            if len(lines) > 3:
                # Look for abstract in first few paragraphs
                first_paragraphs = '\n'.join(lines[:10])
                if any(keyword in first_paragraphs.lower() for keyword in ['abstract', 'summary']):
                    sections['abstract'] = first_paragraphs
        
        return sections
    
    def _extract_key_information(self, text: str) -> Dict[str, List[str]]:
        """Extract key information like keywords, entities, and important phrases."""
        key_info = {
            'keywords': [],
            'named_entities': [],
            'technical_terms': [],
            'numbers_and_stats': []
        }
        
        try:
            # Tokenize text
            sentences = sent_tokenize(text)
            words = word_tokenize(text.lower())
            
            # Remove stopwords and punctuation
            stop_words = set(stopwords.words('english'))
            filtered_words = [word for word in words if word not in stop_words and word not in string.punctuation]
            
            # Extract keywords (frequent non-stopwords)
            word_freq = {}
            for word in filtered_words:
                if len(word) > 3:  # Only consider words longer than 3 characters
                    word_freq[word] = word_freq.get(word, 0) + 1
            
            # Sort by frequency and take top keywords
            sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
            key_info['keywords'] = [word for word, freq in sorted_words[:20] if freq > 1]
            
            # Extract named entities from first few sentences
            sample_sentences = sentences[:5] if len(sentences) > 5 else sentences
            for sentence in sample_sentences:
                try:
                    tokens = word_tokenize(sentence)
                    pos_tags = pos_tag(tokens)
                    named_entities = ne_chunk(pos_tags)
                    
                    for chunk in named_entities:
                        if hasattr(chunk, 'label'):
                            entity = ' '.join([token for token, pos in chunk])
                            key_info['named_entities'].append(entity)
                except:
                    continue
            
            # Extract technical terms (words with specific patterns)
            technical_patterns = [
                r'\b[A-Z]{2,}\b',  # Acronyms
                r'\b\w+(?:-\w+)+\b',  # Hyphenated terms
                r'\b\w*(?:algorithm|method|approach|technique|model|system)\w*\b',  # Technical terms
            ]
            
            for pattern in technical_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                key_info['technical_terms'].extend(matches)
            
            # Extract numbers and statistics
            number_patterns = [
                r'\b\d+\.?\d*%\b',  # Percentages
                r'\b\d+\.?\d*\s*(?:times|fold|×)\b',  # Multipliers
                r'\bp\s*[<>=]\s*0\.\d+\b',  # P-values
                r'\b\d+\.?\d*\s*±\s*\d+\.?\d*\b',  # Plus-minus values
            ]
            
            for pattern in number_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                key_info['numbers_and_stats'].extend(matches)
            
        except Exception as e:
            print(f"Error extracting key information: {e}")
        
        # Remove duplicates and clean up
        for key in key_info:
            key_info[key] = list(set(key_info[key]))[:10]  # Limit to 10 items each
        
        return key_info
    
    def extract_citations(self, text: str) -> List[Dict[str, str]]:
        """
        Extract and parse citations from research paper text.
        
        Args:
            text: Research paper text
            
        Returns:
            List of citation dictionaries
        """
        citations = []
        
        # Citation patterns for different formats
        citation_patterns = [
            # APA format: (Author, Year)
            {
                'pattern': r'\(([^)]*(?:\d{4})[^)]*)\)',
                'format': 'APA',
                'parse_func': self._parse_apa_citation
            },
            # IEEE format: [1], [2], etc.
            {
                'pattern': r'\[(\d+)\]',
                'format': 'IEEE',
                'parse_func': self._parse_ieee_citation
            },
            # Harvard format: Author (Year)
            {
                'pattern': r'([A-Z][a-z]+ (?:et al\.?,? )?\(\d{4}\))',
                'format': 'Harvard',
                'parse_func': self._parse_harvard_citation
            }
        ]
        
        for citation_info in citation_patterns:
            matches = re.findall(citation_info['pattern'], text)
            for match in matches:
                try:
                    parsed_citation = citation_info['parse_func'](match)
                    if parsed_citation:
                        parsed_citation['format'] = citation_info['format']
                        citations.append(parsed_citation)
                except:
                    continue
        
        return citations
    
    def _parse_apa_citation(self, citation: str) -> Optional[Dict[str, str]]:
        """Parse APA format citation."""
        # Extract year
        year_match = re.search(r'\b(\d{4})\b', citation)
        year = year_match.group(1) if year_match else ''
        
        # Extract author (everything before the year)
        author_part = citation.split(year)[0] if year else citation
        author = author_part.strip(' ,;')
        
        return {
            'raw': citation,
            'author': author,
            'year': year,
            'type': 'in_text'
        } if author else None
    
    def _parse_ieee_citation(self, citation: str) -> Optional[Dict[str, str]]:
        """Parse IEEE format citation."""
        return {
            'raw': f'[{citation}]',
            'reference_number': citation,
            'type': 'numbered'
        }
    
    def _parse_harvard_citation(self, citation: str) -> Optional[Dict[str, str]]:
        """Parse Harvard format citation."""
        # Extract year
        year_match = re.search(r'\((\d{4})\)', citation)
        year = year_match.group(1) if year_match else ''
        
        # Extract author
        author = citation.split('(')[0].strip() if '(' in citation else citation
        
        return {
            'raw': citation,
            'author': author,
            'year': year,
            'type': 'in_text'
        } if author else None
    
    def summarize_sections(self, sections: Dict[str, str], max_length: int = 200) -> Dict[str, str]:
        """
        Create brief summaries of each section.
        
        Args:
            sections: Dictionary of section name to content
            max_length: Maximum length for each summary
            
        Returns:
            Dictionary of section summaries
        """
        summaries = {}
        
        for section_name, content in sections.items():
            if not content.strip():
                continue
            
            sentences = sent_tokenize(content)
            if not sentences:
                continue
            
            # For short content, use as is
            if len(content) <= max_length:
                summaries[section_name] = content.strip()
                continue
            
            # For longer content, take first few sentences
            summary_sentences = []
            current_length = 0
            
            for sentence in sentences:
                if current_length + len(sentence) <= max_length:
                    summary_sentences.append(sentence)
                    current_length += len(sentence)
                else:
                    break
            
            if summary_sentences:
                summaries[section_name] = ' '.join(summary_sentences).strip()
            else:
                # If even first sentence is too long, truncate it
                summaries[section_name] = sentences[0][:max_length].strip() + '...'
        
        return summaries


# Convenience functions for direct usage
def preprocess_research_text(text: str) -> Dict[str, str]:
    """Convenience function to preprocess research paper text."""
    processor = TextProcessor()
    return processor.preprocess_text(text)


def extract_research_citations(text: str) -> List[Dict[str, str]]:
    """Convenience function to extract citations from research text."""
    processor = TextProcessor()
    return processor.extract_citations(text)