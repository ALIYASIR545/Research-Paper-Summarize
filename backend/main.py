"""
FastAPI backend for the AI Research Summarizer application.
"""

import os
import io
import tempfile
import asyncio
from pathlib import Path
from typing import Dict, List, Optional, Union

from dotenv import load_dotenv
load_dotenv(encoding="utf-8")  # Load .env with UTF-8 encoding

api_key = os.getenv("OPENAI_API_KEY")  # Explicitly fetch the key

from backend.summarizer import ResearchSummarizer
summarizer = ResearchSummarizer(api_key=api_key)

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, HttpUrl

from .document_processor import DocumentProcessor
from .summarizer import ResearchSummarizer
from .citation_extractor import CitationExtractor

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="AI Research Summarizer API",
    description="API for processing and summarizing research papers from PDFs and URLs",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize processors
doc_processor = DocumentProcessor()
summarizer = None  # Will be initialized when needed
citation_extractor = CitationExtractor()

# Background tasks storage
processing_tasks = {}


# Pydantic models for request/response
class URLRequest(BaseModel):
    url: HttpUrl
    summary_type: Optional[str] = "comprehensive"
    include_citations: Optional[bool] = True


class BatchURLRequest(BaseModel):
    urls: List[HttpUrl]
    summary_type: Optional[str] = "comprehensive"
    include_citations: Optional[bool] = True


class ProcessingStatus(BaseModel):
    task_id: str
    status: str  # "processing", "completed", "failed"
    progress: Optional[int] = None
    result: Optional[Dict] = None
    error: Optional[str] = None


class SummaryRequest(BaseModel):
    content: str
    summary_type: Optional[str] = "comprehensive"
    custom_prompt: Optional[str] = None


class CitationRequest(BaseModel):
    text: str
    metadata: Optional[Dict] = None
    export_format: Optional[str] = "bibtex"


# Helper functions
def get_summarizer() -> ResearchSummarizer:
    """Get or create summarizer instance."""
    global summarizer
    if summarizer is None:
        try:
            summarizer = ResearchSummarizer()
        except ValueError as e:
            raise HTTPException(status_code=500, detail=str(e))
    return summarizer


async def process_document_async(source: Union[str, io.BytesIO], source_type: str, 
                               summary_type: str, include_citations: bool) -> Dict:
    """Asynchronously process a document."""
    try:
        # Process document
        doc_result = doc_processor.process_document(source, source_type)
        
        if not doc_result['success']:
            return {
                'success': False,
                'error': doc_result['error'],
                'document': {},
                'summary': {},
                'citations': {}
            }
        
        result = {
            'success': True,
            'document': doc_result,
            'summary': {},
            'citations': {}
        }
        
        # Generate summary
        try:
            summarizer_instance = get_summarizer()
            summary_result = summarizer_instance.summarize(
                doc_result['content'], 
                summary_type=summary_type
            )
            result['summary'] = summary_result
        except Exception as e:
            result['summary'] = {
                'success': False,
                'error': f'Summarization failed: {str(e)}'
            }
        
        # Extract citations if requested
        if include_citations:
            try:
                content = doc_result['content']
                text_content = content.get('processed_text', content.get('raw_text', ''))
                metadata = doc_result.get('metadata', {})
                
                citations_result = citation_extractor.extract_citations(text_content, metadata)
                result['citations'] = citations_result
            except Exception as e:
                result['citations'] = {
                    'error': f'Citation extraction failed: {str(e)}'
                }
        
        return result
        
    except Exception as e:
        return {
            'success': False,
            'error': f'Document processing failed: {str(e)}',
            'document': {},
            'summary': {},
            'citations': {}
        }


# API Endpoints

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "AI Research Summarizer API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "upload_pdf": "/upload-pdf",
            "process_url": "/process-url",
            "batch_urls": "/batch-urls", 
            "summarize": "/summarize",
            "extract_citations": "/citations",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        # Check if OpenAI API key is available
        api_key = os.getenv('OPENAI_API_KEY')
        openai_available = bool(api_key and api_key != 'your_openai_api_key_here')
        
        return {
            "status": "healthy",
            "components": {
                "document_processor": True,
                "citation_extractor": True,
                "openai_available": openai_available
            }
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "status": "unhealthy",
                "error": str(e)
            }
        )


@app.post("/upload-pdf")
async def upload_pdf(
    file: UploadFile = File(...),
    summary_type: str = "comprehensive",
    include_citations: bool = True
):
    """
    Upload and process a PDF file.
    """
    try:
        # Validate file
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        # Read file content
        content = await file.read()
        
        # Validate file size (50MB limit)
        max_size = 50 * 1024 * 1024
        if len(content) > max_size:
            raise HTTPException(
                status_code=413, 
                detail=f"File too large. Maximum size is {max_size // 1024 // 1024}MB"
            )
        
        # Create BytesIO object
        pdf_buffer = io.BytesIO(content)
        
        # Process document
        result = await process_document_async(
            pdf_buffer, 
            "file", 
            summary_type, 
            include_citations
        )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {str(e)}")


@app.post("/process-url")
async def process_url(request: URLRequest):
    """
    Process a research paper from URL.
    """
    try:
        result = await process_document_async(
            str(request.url),
            "url",
            request.summary_type,
            request.include_citations
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"URL processing failed: {str(e)}")


@app.post("/batch-urls")
async def batch_process_urls(request: BatchURLRequest, background_tasks: BackgroundTasks):
    """
    Process multiple URLs in batch (asynchronously).
    """
    try:
        # Generate task ID
        import uuid
        task_id = str(uuid.uuid4())
        
        # Initialize task status
        processing_tasks[task_id] = {
            "status": "processing",
            "progress": 0,
            "total": len(request.urls),
            "results": [],
            "error": None
        }
        
        # Add background task
        background_tasks.add_task(
            process_batch_background,
            task_id,
            [str(url) for url in request.urls],
            request.summary_type,
            request.include_citations
        )
        
        return {
            "task_id": task_id,
            "status": "accepted",
            "message": f"Processing {len(request.urls)} URLs. Check status at /batch-status/{task_id}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch processing failed: {str(e)}")


@app.get("/batch-status/{task_id}")
async def get_batch_status(task_id: str):
    """
    Get status of batch processing task.
    """
    if task_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return processing_tasks[task_id]


@app.post("/summarize")
async def summarize_text(request: SummaryRequest):
    """
    Generate summary from provided text content.
    """
    try:
        summarizer_instance = get_summarizer()
        
        result = summarizer_instance.summarize(
            request.content,
            summary_type=request.summary_type,
            custom_prompt=request.custom_prompt
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")


@app.post("/citations")
async def extract_citations(request: CitationRequest):
    """
    Extract citations from text and optionally export in specified format.
    """
    try:
        citations = citation_extractor.extract_citations(request.text, request.metadata)
        
        if request.export_format:
            exported = citation_extractor.export_citations(citations, request.export_format)
            
            if request.export_format == 'bibtex':
                return PlainTextResponse(
                    content=exported,
                    media_type="text/plain",
                    headers={"Content-Disposition": "attachment; filename=citations.bib"}
                )
            elif request.export_format == 'csv':
                return PlainTextResponse(
                    content=exported,
                    media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=citations.csv"}
                )
        
        return citations
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Citation extraction failed: {str(e)}")


@app.get("/supported-formats")
async def get_supported_formats():
    """
    Get information about supported file formats and processing options.
    """
    return {
        "file_formats": doc_processor.get_supported_formats(),
        "summary_types": [
            "comprehensive",
            "quick", 
            "section_based",
            "methods_focus",
            "results_focus"
        ],
        "citation_formats": ["bibtex", "json", "csv"],
        "limits": {
            "max_file_size_mb": 50,
            "max_batch_size": 10
        }
    }


@app.get("/models")
async def get_available_models():
    """
    Get available AI models for summarization.
    """
    try:
        summarizer_instance = get_summarizer()
        return {
            "available_models": summarizer_instance.get_available_models(),
            "current_model": summarizer_instance.model
        }
    except Exception as e:
        return {
            "error": f"Could not retrieve models: {str(e)}",
            "available_models": [],
            "current_model": None
        }


# Background tasks
async def process_batch_background(task_id: str, urls: List[str], summary_type: str, include_citations: bool):
    """
    Background task for processing multiple URLs.
    """
    try:
        results = []
        total = len(urls)
        
        for i, url in enumerate(urls):
            try:
                result = await process_document_async(url, "url", summary_type, include_citations)
                results.append({
                    "url": url,
                    "index": i,
                    "result": result
                })
                
                # Update progress
                processing_tasks[task_id]["progress"] = i + 1
                processing_tasks[task_id]["results"] = results
                
            except Exception as e:
                results.append({
                    "url": url,
                    "index": i,
                    "error": str(e)
                })
        
        # Mark as completed
        processing_tasks[task_id]["status"] = "completed"
        processing_tasks[task_id]["progress"] = total
        processing_tasks[task_id]["results"] = results
        
    except Exception as e:
        processing_tasks[task_id]["status"] = "failed"
        processing_tasks[task_id]["error"] = str(e)


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc)
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    
    uvicorn.run(
        "backend.main:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )