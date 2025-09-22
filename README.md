# AI-Powered Research Summarizer

A comprehensive research paper summarization tool that processes PDFs and URLs to generate structured summaries with citation extraction and BibTeX export capabilities.

## Features

### Core Features
- Accept PDFs and URLs as input sources
- Generate structured bullet-point summaries of research papers
- Extract and highlight key methods, results, and limitations
- Citation extraction and BibTeX export functionality

### Tech Stack
- **Backend**: FastAPI for API development
- **Frontend**: Streamlit for web interface
- **PDF Processing**: PyPDF2, pdfplumber
- **Web Scraping**: requests, BeautifulSoup
- **AI Integration**: OpenAI API
- **Citation Management**: Custom BibTeX generation

### Key Components
- Document ingestion system (PDF upload and URL fetching)
- Text extraction and preprocessing pipeline
- AI-powered summarization engine
- Citation parsing and BibTeX generation
- Web interface for easy interaction
- Structured output formatting (bullet points, sections)

## Installation

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application: `streamlit run app.py`
4. Enter your OpenAI API key in the web interface when prompted

## Usage

1. Access the web interface
2. Upload a PDF file or enter a URL
3. Click "Process" to generate summary
4. View structured summary with key findings
5. Export citations in BibTeX format

## Project Structure

```
├── app.py                 # Main Streamlit application
├── backend/
│   ├── __init__.py
│   ├── main.py           # FastAPI backend
│   ├── document_processor.py
│   ├── summarizer.py
│   └── citation_extractor.py
├── utils/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── url_processor.py
│   └── text_processor.py
├── requirements.txt
└── .env
```