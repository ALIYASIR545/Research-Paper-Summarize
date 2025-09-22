"""
AI Research Summarizer - Streamlit Web Interface
"""

import streamlit as st
import requests
import json
import io
from typing import Dict, List, Optional
import pandas as pd
from datetime import datetime
import os
from dotenv import load_dotenv

from backend.document_processor import DocumentProcessor
from backend.summarizer import ResearchSummarizer
from backend.citation_extractor import CitationExtractor

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Research Summarizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'processed_documents' not in st.session_state:
    st.session_state.processed_documents = []
if 'current_result' not in st.session_state:
    st.session_state.current_result = None


@st.cache_resource
def get_processors(api_key=None):
    """Initialize and cache processors."""
    try:
        doc_processor = DocumentProcessor()
        summarizer = ResearchSummarizer(api_key=api_key) if api_key else None
        citation_extractor = CitationExtractor()
        return doc_processor, summarizer, citation_extractor
    except Exception as e:
        st.error(f"Error initializing processors: {str(e)}")
        return None, None, None


def display_header():
    """Display the main header."""
    st.title("🔬 AI-Powered Research Summarizer")
    st.markdown("""
    **Transform research papers into structured, actionable insights**
    
    Upload PDFs or provide URLs to automatically extract key findings, methodologies, 
    results, and citations from academic papers.
    """)
    

def display_sidebar():
    """Display the sidebar with configuration options."""
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Summary type selection
        summary_type = st.selectbox(
            "Summary Type",
            options=[
                "comprehensive",
                "quick", 
                "section_based",
                "methods_focus",
                "results_focus"
            ],
            index=0,
            help="Choose the type of summary to generate"
        )
        
        # Processing options
        st.subheader("Processing Options")
        include_citations = st.checkbox("Extract Citations", value=True)
        include_bibtex = st.checkbox("Generate BibTeX", value=True)
        
        # API Key configuration
        st.subheader("🔑 OpenAI API Key")
        
        # Initialize API key in session state if not present
        if 'api_key' not in st.session_state:
            st.session_state.api_key = ""
        
        # API key input with password masking
        api_key_input = st.text_input(
            "Enter your OpenAI API Key",
            type="password",
            value=st.session_state.api_key,
            placeholder="sk-...",
            help="Your API key will be stored in the session and not saved permanently"
        )
        
        # Update session state if input changes
        if api_key_input != st.session_state.api_key:
            st.session_state.api_key = api_key_input
            st.rerun()
        
        if st.session_state.api_key:
            st.success("✅ API Key provided")
        else:
            st.warning("⚠️ OpenAI API Key not configured")
            st.markdown("""
            To enable AI summarization:
            1. Get an API key from [OpenAI](https://platform.openai.com/api-keys)
            2. Enter it in the field above
            """)
        
        # Processing history
        if st.session_state.processed_documents:
            st.subheader("📚 Processing History")
            for i, doc in enumerate(st.session_state.processed_documents[-5:], 1):
                timestamp = doc.get('timestamp', 'Unknown')
                title = doc.get('title', f'Document {i}')[:30] + '...' if len(doc.get('title', '')) > 30 else doc.get('title', f'Document {i}')
                
                if st.button(f"{i}. {title}", key=f"history_{i}"):
                    st.session_state.current_result = doc
                    st.rerun()
        
        return summary_type, include_citations, include_bibtex


def process_document(source, source_type, summary_type, include_citations, include_bibtex):
    """Process a document and return results."""
    # Get API key from session state
    api_key = st.session_state.get('api_key', '')
    
    doc_processor, summarizer, citation_extractor = get_processors(api_key=api_key)
    
    if not doc_processor:
        return None
    
    # Initialize progress
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Process document
        status_text.text("📄 Processing document...")
        progress_bar.progress(20)
        
        doc_result = doc_processor.process_document(source, source_type)
        
        if not doc_result['success']:
            st.error(f"Document processing failed: {doc_result['error']}")
            return None
        
        # Step 2: Generate summary
        status_text.text("🤖 Generating AI summary...")
        progress_bar.progress(50)
        
        summary_result = {}
        if summarizer:
            try:
                summary_result = summarizer.summarize(
                    doc_result['content'],
                    summary_type=summary_type
                )
            except Exception as e:
                st.warning(f"Summary generation failed: {str(e)}")
                summary_result = {'success': False, 'error': str(e)}
        else:
            summary_result = {'success': False, 'error': 'OpenAI API key not configured'}
        
        # Step 3: Extract citations
        status_text.text("📚 Extracting citations...")
        progress_bar.progress(75)
        
        citations_result = {}
        bibtex_content = ""
        
        if include_citations and citation_extractor:
            try:
                content = doc_result['content']
                text_content = content.get('processed_text', content.get('raw_text', ''))
                metadata = doc_result.get('metadata', {})
                
                citations_result = citation_extractor.extract_citations(text_content, metadata)
                
                if include_bibtex:
                    bibtex_content = citation_extractor.generate_bibtex(citations_result, metadata)
                    
            except Exception as e:
                st.warning(f"Citation extraction failed: {str(e)}")
                citations_result = {'error': str(e)}
        
        # Complete
        status_text.text("✅ Processing complete!")
        progress_bar.progress(100)
        
        # Compile results
        result = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'source_type': source_type,
            'source': str(source) if isinstance(source, str) else f"Uploaded PDF",
            'title': doc_result.get('metadata', {}).get('title', 'Untitled Document'),
            'document': doc_result,
            'summary': summary_result,
            'citations': citations_result,
            'bibtex': bibtex_content,
            'processing_config': {
                'summary_type': summary_type,
                'include_citations': include_citations,
                'include_bibtex': include_bibtex
            }
        }
        
        # Add to history
        st.session_state.processed_documents.append(result)
        
        # Clear progress
        progress_bar.empty()
        status_text.empty()
        
        return result
        
    except Exception as e:
        st.error(f"Processing error: {str(e)}")
        progress_bar.empty()
        status_text.empty()
        return None


def display_document_info(result: Dict):
    """Display document information."""
    st.subheader("📄 Document Information")
    
    doc_info = result['document']
    metadata = doc_info.get('metadata', {})
    content = doc_info.get('content', {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Source Type", result['source_type'].title())
        if 'statistics' in content:
            stats = content['statistics']
            st.metric("Word Count", f"{stats.get('word_count', 0):,}")
            st.metric("Sentences", f"{stats.get('sentence_count', 0):,}")
        
    with col2:
        st.metric("Processing Time", result['timestamp'])
        if metadata.get('pdf_metadata', {}).get('pages'):
            st.metric("Pages", metadata['pdf_metadata']['pages'])
        
        processing_method = metadata.get('processing_method', 'Unknown')
        st.metric("Extraction Method", processing_method.replace('_', ' ').title())
    
    # Display metadata in expandable section
    if metadata:
        with st.expander("📋 Detailed Metadata", expanded=False):
            filtered_metadata = {k: v for k, v in metadata.items() if v and k not in ['pdf_metadata']}
            if filtered_metadata:
                st.json(filtered_metadata)


def display_summary(summary_result: Dict):
    """Display the AI-generated summary."""
    st.subheader("🤖 AI-Generated Summary")
    
    if not summary_result.get('success', False):
        error_msg = summary_result.get('error', 'Unknown error')
        if 'insufficient_quota' in error_msg or 'exceeded your current quota' in error_msg:
            st.error("OpenAI API quota exceeded. Please check your billing details or use a different API key.")
            with st.expander("Detailed Error"):
                st.error(error_msg)
        else:
            st.error(f"Summary generation failed: {error_msg}")
        return
    
    summary_data = summary_result.get('summary', {})
    
    if 'text_summary' in summary_data:
        # Plain text summary
        st.markdown(summary_data['text_summary'])
    else:
        # Structured summary
        for key, value in summary_data.items():
            if key in ['title', 'main_contribution', 'implications', 'executive_summary']:
                st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
            elif key in ['authors', 'keywords']:
                if isinstance(value, list):
                    st.markdown(f"**{key.title()}:** {', '.join(value)}")
                else:
                    st.markdown(f"**{key.title()}:** {value}")
            elif key in ['key_findings', 'methodology', 'results', 'limitations']:
                if isinstance(value, list) and value:
                    st.markdown(f"**{key.replace('_', ' ').title()}:**")
                    for item in value:
                        st.markdown(f"{item}")
    
    # Display metadata
    metadata = summary_result.get('metadata', {})
    if metadata:
        with st.expander("🔍 Summary Metadata", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Model Used", metadata.get('model_used', 'Unknown'))
                st.metric("Summary Type", metadata.get('summary_type', 'Unknown'))
            with col2:
                st.metric("Total Tokens", f"{metadata.get('tokens_used', 0):,}")
                st.metric("Completion Tokens", f"{metadata.get('completion_tokens', 0):,}")


def display_citations(citations_result: Dict, bibtex_content: str = ""):
    """Display citations and BibTeX."""
    st.subheader("📚 Citations & References")
    
    if 'error' in citations_result:
        st.error(f"Citation extraction failed: {citations_result['error']}")
        return
    
    # Citation statistics
    stats = citations_result.get('statistics', {})
    if stats:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("In-text Citations", stats.get('total_in_text_citations', 0))
        with col2:
            st.metric("References", stats.get('total_references', 0))
        with col3:
            st.metric("With DOI", stats.get('has_doi', 0))
        with col4:
            st.metric("With URL", stats.get('has_url', 0))
    
    # Reference list
    references = citations_result.get('reference_list', [])
    if references:
        st.markdown("### 📖 Reference List")
        
        # Create DataFrame for better display
        ref_data = []
        for ref in references:
            authors = ', '.join(ref.get('authors', [])) if isinstance(ref.get('authors'), list) else ref.get('authors', '')
            ref_data.append({
                'Number': ref.get('number', ''),
                'Title': ref.get('title', '')[:60] + '...' if len(ref.get('title', '')) > 60 else ref.get('title', ''),
                'Authors': authors[:40] + '...' if len(authors) > 40 else authors,
                'Year': ref.get('year', ''),
                'Journal': ref.get('journal', ''),
                'DOI': '✓' if ref.get('doi') else '',
                'URL': '✓' if ref.get('url') else ''
            })
        
        if ref_data:
            df = pd.DataFrame(ref_data)
            st.dataframe(df, use_container_width=True)
    
    # BibTeX export
    if bibtex_content:
        st.markdown("### 📝 BibTeX Export")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.code(bibtex_content, language='bibtex')
        with col2:
            st.download_button(
                label="💾 Download BibTeX",
                data=bibtex_content,
                file_name=f"citations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.bib",
                mime="text/plain"
            )


def display_sections(content: Dict):
    """Display extracted sections from the document."""
    sections = content.get('sections', {})
    
    if not sections:
        return
    
    st.subheader("📑 Document Sections")
    
    # Create tabs for different sections
    section_names = list(sections.keys())
    if section_names:
        tabs = st.tabs([name.title() for name in section_names])
        
        for i, (section_name, section_content) in enumerate(sections.items()):
            with tabs[i]:
                if section_content.strip():
                    st.markdown(section_content)
                else:
                    st.info("No content extracted for this section.")


def display_key_information(content: Dict):
    """Display key information extracted from the document."""
    key_info = content.get('key_information', {})
    
    if not key_info:
        return
    
    st.subheader("🔑 Key Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Keywords
        keywords = key_info.get('keywords', [])
        if keywords:
            st.markdown("**🏷️ Keywords:**")
            for keyword in keywords[:10]:
                st.markdown(f"• {keyword}")
        
        # Technical terms
        tech_terms = key_info.get('technical_terms', [])
        if tech_terms:
            st.markdown("**🔧 Technical Terms:**")
            for term in tech_terms[:10]:
                st.markdown(f"• {term}")
    
    with col2:
        # Named entities
        entities = key_info.get('named_entities', [])
        if entities:
            st.markdown("**👥 Named Entities:**")
            for entity in entities[:10]:
                st.markdown(f"• {entity}")
        
        # Numbers and statistics
        numbers = key_info.get('numbers_and_stats', [])
        if numbers:
            st.markdown("**📊 Numbers & Statistics:**")
            for number in numbers[:10]:
                st.markdown(f"• {number}")


def display_results(result: Dict):
    """Display processing results in organized tabs."""
    if not result:
        return
    
    # Create main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📋 Overview",
        "🤖 Summary", 
        "📚 Citations",
        "📑 Sections",
        "🔑 Key Info"
    ])
    
    with tab1:
        display_document_info(result)
        
        # Raw content preview
        content = result['document'].get('content', {})
        raw_text = content.get('raw_text', '')
        if raw_text:
            with st.expander("📄 Raw Text Preview", expanded=False):
                st.text_area(
                    "Document Content",
                    value=raw_text[:2000] + "..." if len(raw_text) > 2000 else raw_text,
                    height=300,
                    disabled=True
                )
    
    with tab2:
        display_summary(result.get('summary', {}))
    
    with tab3:
        display_citations(
            result.get('citations', {}), 
            result.get('bibtex', '')
        )
    
    with tab4:
        content = result['document'].get('content', {})
        display_sections(content)
    
    with tab5:
        content = result['document'].get('content', {})
        display_key_information(content)


def main():
    """Main application function."""
    # Display header
    display_header()
    
    # Display sidebar and get configuration
    summary_type, include_citations, include_bibtex = display_sidebar()
    
    # Main input area
    st.header("📥 Input Source")
    
    # Input method selection
    input_method = st.radio(
        "Choose input method:",
        options=["Upload PDF", "Enter URL", "Batch URLs"],
        horizontal=True
    )
    
    if input_method == "Upload PDF":
        uploaded_file = st.file_uploader(
            "Upload a PDF research paper",
            type=['pdf'],
            help="Upload a PDF file (max 50MB)"
        )
        
        if uploaded_file is not None:
            if st.button("🚀 Process PDF", type="primary", use_container_width=True):
                # Create BytesIO object from uploaded file
                pdf_content = io.BytesIO(uploaded_file.read())
                
                with st.spinner("Processing PDF..."):
                    result = process_document(
                        pdf_content,
                        "file",
                        summary_type,
                        include_citations,
                        include_bibtex
                    )
                    
                if result:
                    st.session_state.current_result = result
                    st.success("✅ PDF processed successfully!")
                    st.rerun()
    
    elif input_method == "Enter URL":
        url = st.text_input(
            "Enter research paper URL",
            placeholder="https://arxiv.org/pdf/...",
            help="Enter URL to a research paper (PDF) or academic webpage"
        )
        
        if url and st.button("🚀 Process URL", type="primary", use_container_width=True):
            with st.spinner("Processing URL..."):
                result = process_document(
                    url,
                    "url", 
                    summary_type,
                    include_citations,
                    include_bibtex
                )
                
            if result:
                st.session_state.current_result = result
                st.success("✅ URL processed successfully!")
                st.rerun()
    
    elif input_method == "Batch URLs":
        st.info("🚧 Batch processing feature - Enter multiple URLs (one per line)")
        
        urls_text = st.text_area(
            "Enter URLs (one per line)",
            height=150,
            placeholder="https://arxiv.org/pdf/paper1.pdf\nhttps://arxiv.org/pdf/paper2.pdf\nhttps://example.com/paper3.pdf"
        )
        
        if urls_text and st.button("🚀 Process Batch", type="primary", use_container_width=True):
            urls = [url.strip() for url in urls_text.split('\n') if url.strip()]
            
            if len(urls) > 10:
                st.warning("⚠️ Batch processing is limited to 10 URLs at a time")
                urls = urls[:10]
            
            batch_results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, url in enumerate(urls):
                status_text.text(f"Processing URL {i+1}/{len(urls)}: {url[:50]}...")
                progress_bar.progress((i) / len(urls))
                
                result = process_document(
                    url,
                    "url",
                    summary_type, 
                    include_citations,
                    include_bibtex
                )
                
                batch_results.append({
                    'url': url,
                    'result': result,
                    'success': result is not None
                })
            
            progress_bar.progress(1.0)
            status_text.text("✅ Batch processing complete!")
            
            # Display batch results summary
            st.subheader("📊 Batch Results Summary")
            
            successful = sum(1 for r in batch_results if r['success'])
            st.metric("Successful Processes", f"{successful}/{len(urls)}")
            
            # Display individual results
            for i, batch_result in enumerate(batch_results):
                with st.expander(f"Result {i+1}: {batch_result['url'][:50]}...", 
                               expanded=False):
                    if batch_result['success']:
                        st.success("✅ Processed successfully")
                        if st.button(f"View Results", key=f"batch_view_{i}"):
                            st.session_state.current_result = batch_result['result']
                            st.rerun()
                    else:
                        st.error("❌ Processing failed")
    
    # Display results if available
    if st.session_state.current_result:
        st.header("📊 Results")
        display_results(st.session_state.current_result)
        
        # Clear results button
        if st.button("🗑️ Clear Results"):
            st.session_state.current_result = None
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>AI Research Summarizer v1.0 | Built with Streamlit, FastAPI, and OpenAI</p>
        <p>🔬 Transform research papers into actionable insights</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()