"""
Document processor that combines PDF and URL processing capabilities.
"""

import os
import io
from pathlib import Path
from typing import Dict, List, Optional, Union
from urllib.parse import urlparse

from utils.pdf_processor import PDFProcessor
from utils.url_processor import URLProcessor
from utils.text_processor import TextProcessor


class DocumentProcessor:
    """
    Main document processor that handles both PDF files and URLs,
    extracting and preprocessing content for summarization.
    """
    
    def __init__(self, upload_dir: str = "uploads"):
        self.pdf_processor = PDFProcessor()
        self.url_processor = URLProcessor()
        self.text_processor = TextProcessor()
        self.upload_dir = Path(upload_dir)
        
        # Create upload directory if it doesn't exist
        self.upload_dir.mkdir(exist_ok=True)
        
        # Supported file types
        self.supported_extensions = {'.pdf'}
        
        # Maximum file size (50MB by default)
        self.max_file_size = 50 * 1024 * 1024
    
    def process_document(self, source: Union[str, io.BytesIO], source_type: str = "auto") -> Dict:
        """
        Process a document from either a URL or file.
        
        Args:
            source: URL string or file-like object
            source_type: "url", "file", or "auto" to auto-detect
            
        Returns:
            Dict containing processed content and metadata
        """
        try:
            # Auto-detect source type if not specified
            if source_type == "auto":
                source_type = self._detect_source_type(source)
            
            # Process based on source type
            if source_type == "url":
                return self._process_url(source)
            elif source_type == "file":
                return self._process_file(source)
            else:
                return {
                    'success': False,
                    'error': f'Unsupported source type: {source_type}',
                    'content': {},
                    'metadata': {}
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': f'Document processing failed: {str(e)}',
                'content': {},
                'metadata': {}
            }
    
    def process_batch(self, sources: List[Dict]) -> List[Dict]:
        """
        Process multiple documents in batch.
        
        Args:
            sources: List of dicts with 'source' and optionally 'source_type'
            
        Returns:
            List of processing results
        """
        results = []
        
        for i, source_info in enumerate(sources):
            try:
                source = source_info.get('source')
                source_type = source_info.get('source_type', 'auto')
                
                result = self.process_document(source, source_type)
                result['batch_index'] = i
                results.append(result)
                
            except Exception as e:
                results.append({
                    'success': False,
                    'error': f'Batch item {i} failed: {str(e)}',
                    'content': {},
                    'metadata': {},
                    'batch_index': i
                })
        
        return results
    
    def _detect_source_type(self, source: Union[str, io.BytesIO]) -> str:
        """Detect whether source is a URL or file."""
        if isinstance(source, str):
            # Check if it's a URL
            parsed = urlparse(source)
            if parsed.scheme in ['http', 'https', 'ftp']:
                return "url"
            elif os.path.exists(source):
                return "file"
            else:
                # Assume it's a URL if it contains domain-like patterns
                if '.' in source and not os.path.exists(source):
                    return "url"
                return "file"
        else:
            # Assume file-like object
            return "file"
    
    def _process_url(self, url: str) -> Dict:
        """Process content from URL."""
        try:
            # Extract content from URL
            url_result = self.url_processor.extract_content(url)
            
            if not url_result['success']:
                return {
                    'success': False,
                    'error': url_result.get('error', 'URL processing failed'),
                    'content': {},
                    'metadata': url_result.get('metadata', {})
                }
            
            # Process the extracted text
            processed_text = self.text_processor.preprocess_text(url_result['content'])
            
            # Extract citations
            citations = self.text_processor.extract_citations(url_result['content'])
            
            # Combine all information
            content = {
                'raw_text': url_result['content'],
                'processed_text': processed_text['cleaned_text'],
                'sections': processed_text['sections'],
                'key_information': processed_text['key_information'],
                'citations': citations,
                'statistics': {
                    'word_count': processed_text['word_count'],
                    'sentence_count': processed_text['sentence_count'],
                    'section_count': len(processed_text['sections'])
                }
            }
            
            # Combine metadata
            metadata = {
                **url_result['metadata'],
                'source_type': 'url',
                'processing_method': 'url_extraction'
            }
            
            return {
                'success': True,
                'content': content,
                'metadata': metadata
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'URL processing error: {str(e)}',
                'content': {},
                'metadata': {'source_type': 'url'}
            }
    
    def _process_file(self, file_source: Union[str, Path, io.BytesIO]) -> Dict:
        """Process content from file."""
        try:
            # Check if it's a PDF
            if isinstance(file_source, (str, Path)):
                file_path = Path(file_source)
                if not file_path.exists():
                    return {
                        'success': False,
                        'error': 'File does not exist',
                        'content': {},
                        'metadata': {'source_type': 'file'}
                    }
                
                # Check file extension
                if file_path.suffix.lower() not in self.supported_extensions:
                    return {
                        'success': False,
                        'error': f'Unsupported file type: {file_path.suffix}',
                        'content': {},
                        'metadata': {'source_type': 'file', 'file_path': str(file_path)}
                    }
                
                # Check file size
                file_size = file_path.stat().st_size
                if file_size > self.max_file_size:
                    return {
                        'success': False,
                        'error': f'File too large: {file_size / 1024 / 1024:.1f}MB (max: {self.max_file_size / 1024 / 1024:.1f}MB)',
                        'content': {},
                        'metadata': {'source_type': 'file', 'file_path': str(file_path)}
                    }
            
            # Extract text from PDF
            pdf_result = self.pdf_processor.extract_text(file_source)
            
            if not pdf_result['success']:
                return {
                    'success': False,
                    'error': 'PDF text extraction failed',
                    'content': {},
                    'metadata': {
                        'source_type': 'file',
                        'pdf_metadata': pdf_result.get('metadata', {})
                    }
                }
            
            # Process the extracted text
            processed_text = self.text_processor.preprocess_text(pdf_result['text'])
            
            # Extract citations
            citations = self.text_processor.extract_citations(pdf_result['text'])
            
            # Combine all information
            content = {
                'raw_text': pdf_result['text'],
                'processed_text': processed_text['cleaned_text'],
                'sections': processed_text['sections'],
                'key_information': processed_text['key_information'],
                'citations': citations,
                'statistics': {
                    'word_count': processed_text['word_count'],
                    'sentence_count': processed_text['sentence_count'],
                    'section_count': len(processed_text['sections'])
                }
            }
            
            # Combine metadata
            metadata = {
                'source_type': 'file',
                'processing_method': 'pdf_extraction',
                'extraction_method': pdf_result['method_used'],
                'pdf_metadata': pdf_result['metadata']
            }
            
            if isinstance(file_source, (str, Path)):
                metadata['file_path'] = str(file_source)
                metadata['file_name'] = Path(file_source).name
            
            return {
                'success': True,
                'content': content,
                'metadata': metadata
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'File processing error: {str(e)}',
                'content': {},
                'metadata': {'source_type': 'file'}
            }
    
    def validate_input(self, source: Union[str, io.BytesIO], source_type: str = "auto") -> Dict[str, Union[bool, str]]:
        """
        Validate input before processing.
        
        Args:
            source: Source to validate
            source_type: Type of source
            
        Returns:
            Dict with validation result
        """
        try:
            # Auto-detect if needed
            if source_type == "auto":
                source_type = self._detect_source_type(source)
            
            if source_type == "url":
                # Basic URL validation
                if not isinstance(source, str):
                    return {'valid': False, 'error': 'URL must be a string'}
                
                parsed = urlparse(source)
                if not parsed.netloc:
                    return {'valid': False, 'error': 'Invalid URL format'}
                
                if parsed.scheme not in ['http', 'https']:
                    return {'valid': False, 'error': 'Only HTTP/HTTPS URLs are supported'}
                
            elif source_type == "file":
                if isinstance(source, (str, Path)):
                    file_path = Path(source)
                    
                    if not file_path.exists():
                        return {'valid': False, 'error': 'File does not exist'}
                    
                    if file_path.suffix.lower() not in self.supported_extensions:
                        return {'valid': False, 'error': f'Unsupported file type: {file_path.suffix}'}
                    
                    file_size = file_path.stat().st_size
                    if file_size > self.max_file_size:
                        return {'valid': False, 'error': f'File too large (max: {self.max_file_size / 1024 / 1024:.1f}MB)'}
                    
                    # Check if it's a valid PDF
                    if not self.pdf_processor.is_valid_pdf(file_path):
                        return {'valid': False, 'error': 'Invalid or corrupted PDF file'}
                
                elif hasattr(source, 'read'):
                    # File-like object validation
                    if not self.pdf_processor.is_valid_pdf(source):
                        return {'valid': False, 'error': 'Invalid or corrupted PDF content'}
                else:
                    return {'valid': False, 'error': 'Invalid file source'}
            
            else:
                return {'valid': False, 'error': f'Unsupported source type: {source_type}'}
            
            return {'valid': True, 'error': None}
            
        except Exception as e:
            return {'valid': False, 'error': f'Validation error: {str(e)}'}
    
    def get_supported_formats(self) -> Dict[str, List[str]]:
        """Get supported input formats."""
        return {
            'file_extensions': list(self.supported_extensions),
            'url_schemes': ['http', 'https'],
            'max_file_size_mb': self.max_file_size / 1024 / 1024
        }


# Convenience function for direct usage
def process_document(source: Union[str, io.BytesIO], source_type: str = "auto") -> Dict:
    """
    Convenience function to process a document.
    
    Args:
        source: URL string or file path/object
        source_type: "url", "file", or "auto"
        
    Returns:
        Dict containing processed content and metadata
    """
    processor = DocumentProcessor()
    return processor.process_document(source, source_type)