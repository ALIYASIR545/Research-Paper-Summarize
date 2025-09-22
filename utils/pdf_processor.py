"""
PDF processing utilities for extracting text from PDF files.
"""

import io
from pathlib import Path
from typing import Dict, List, Optional, Union

import PyPDF2
import pdfplumber
from pypdf import PdfReader


class PDFProcessor:
    """Handle PDF text extraction with multiple fallback methods."""
    
    def __init__(self):
        self.supported_formats = ['.pdf']
    
    def extract_text_pypdf2(self, pdf_path: Union[str, Path, io.BytesIO]) -> str:
        """Extract text using PyPDF2."""
        try:
            if isinstance(pdf_path, (str, Path)):
                with open(pdf_path, 'rb') as file:
                    reader = PyPDF2.PdfReader(file)
                    text = ""
                    for page in reader.pages:
                        text += page.extract_text() + "\n"
                    return text
            else:  # BytesIO object
                reader = PyPDF2.PdfReader(pdf_path)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"PyPDF2 extraction failed: {e}")
            return ""
    
    def extract_text_pdfplumber(self, pdf_path: Union[str, Path, io.BytesIO]) -> str:
        """Extract text using pdfplumber (better for complex layouts)."""
        try:
            if isinstance(pdf_path, (str, Path)):
                with pdfplumber.open(pdf_path) as pdf:
                    text = ""
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                    return text
            else:  # BytesIO object
                with pdfplumber.open(pdf_path) as pdf:
                    text = ""
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                    return text
        except Exception as e:
            print(f"pdfplumber extraction failed: {e}")
            return ""
    
    def extract_text_pypdf(self, pdf_path: Union[str, Path, io.BytesIO]) -> str:
        """Extract text using pypdf."""
        try:
            if isinstance(pdf_path, (str, Path)):
                with open(pdf_path, 'rb') as file:
                    reader = PdfReader(file)
                    text = ""
                    for page in reader.pages:
                        text += page.extract_text() + "\n"
                    return text
            else:  # BytesIO object
                reader = PdfReader(pdf_path)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"pypdf extraction failed: {e}")
            return ""
    
    def extract_text(self, pdf_path: Union[str, Path, io.BytesIO]) -> Dict[str, Union[str, Dict]]:
        """
        Extract text from PDF using multiple methods with fallbacks.
        
        Args:
            pdf_path: Path to PDF file or BytesIO object
            
        Returns:
            Dict containing extracted text and metadata
        """
        methods = [
            ("pdfplumber", self.extract_text_pdfplumber),
            ("pypdf", self.extract_text_pypdf),
            ("PyPDF2", self.extract_text_pypdf2)
        ]
        
        text = ""
        successful_method = None
        
        # Try each extraction method until one succeeds
        for method_name, method_func in methods:
            try:
                extracted = method_func(pdf_path)
                if extracted and len(extracted.strip()) > 0:
                    text = extracted
                    successful_method = method_name
                    break
            except Exception as e:
                print(f"Method {method_name} failed: {e}")
                continue
        
        # Get basic metadata
        metadata = self._extract_metadata(pdf_path)
        
        return {
            'text': text,
            'method_used': successful_method,
            'metadata': metadata,
            'success': bool(text.strip())
        }
    
    def _extract_metadata(self, pdf_path: Union[str, Path, io.BytesIO]) -> Dict:
        """Extract basic metadata from PDF."""
        metadata = {
            'pages': 0,
            'title': '',
            'author': '',
            'subject': '',
            'creator': '',
            'creation_date': None
        }
        
        try:
            if isinstance(pdf_path, (str, Path)):
                with open(pdf_path, 'rb') as file:
                    reader = PyPDF2.PdfReader(file)
                    metadata['pages'] = len(reader.pages)
                    
                    if reader.metadata:
                        metadata.update({
                            'title': reader.metadata.get('/Title', ''),
                            'author': reader.metadata.get('/Author', ''),
                            'subject': reader.metadata.get('/Subject', ''),
                            'creator': reader.metadata.get('/Creator', ''),
                            'creation_date': reader.metadata.get('/CreationDate', None)
                        })
            else:  # BytesIO object
                reader = PyPDF2.PdfReader(pdf_path)
                metadata['pages'] = len(reader.pages)
                
                if reader.metadata:
                    metadata.update({
                        'title': reader.metadata.get('/Title', ''),
                        'author': reader.metadata.get('/Author', ''),
                        'subject': reader.metadata.get('/Subject', ''),
                        'creator': reader.metadata.get('/Creator', ''),
                        'creation_date': reader.metadata.get('/CreationDate', None)
                    })
        except Exception as e:
            print(f"Metadata extraction failed: {e}")
        
        return metadata
    
    def is_valid_pdf(self, file_path: Union[str, Path, io.BytesIO]) -> bool:
        """Check if the file is a valid PDF."""
        try:
            if isinstance(file_path, (str, Path)):
                with open(file_path, 'rb') as file:
                    PyPDF2.PdfReader(file)
            else:  # BytesIO object
                PyPDF2.PdfReader(file_path)
            return True
        except Exception:
            return False


# Convenience function for direct usage
def extract_pdf_text(pdf_path: Union[str, Path, io.BytesIO]) -> Dict[str, Union[str, Dict]]:
    """
    Convenience function to extract text from PDF.
    
    Args:
        pdf_path: Path to PDF file or BytesIO object
        
    Returns:
        Dict containing extracted text and metadata
    """
    processor = PDFProcessor()
    return processor.extract_text(pdf_path)