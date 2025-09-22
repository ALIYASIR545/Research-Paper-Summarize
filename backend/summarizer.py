"""
AI-powered summarization engine using OpenAI API for research papers.
"""

import os
import json
from typing import Dict, List, Optional, Union
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class ResearchSummarizer:
    """
    AI-powered research paper summarizer using OpenAI GPT models.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """
        Initialize the summarizer.
        
        Args:
            api_key: OpenAI API key (will use env var OPENAI_API_KEY if not provided)
            model: OpenAI model to use for summarization
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        
        # Summarization prompts for different types of content
        self.prompts = {
            'comprehensive': """
You are an expert academic researcher. Analyze the following research paper and provide a comprehensive structured summary.

Paper Content:
{content}

Please provide a summary in the following JSON format:
{{
    "title": "Paper title (if available)",
    "authors": ["List of authors if available"],
    "main_contribution": "Primary contribution in 2-3 sentences",
    "key_findings": [
        "• Key finding 1",
        "• Key finding 2", 
        "• Key finding 3"
    ],
    "methodology": [
        "• Method/approach 1",
        "• Method/approach 2"
    ],
    "results": [
        "• Result 1",
        "• Result 2"
    ],
    "limitations": [
        "• Limitation 1",
        "• Limitation 2"
    ],
    "implications": "Broader implications and significance",
    "keywords": ["keyword1", "keyword2", "keyword3"],
    "executive_summary": "A concise 3-4 sentence summary of the entire paper"
}}

Focus on extracting the most important information and present it clearly in bullet points where requested.
""",
            
            'quick': """
You are an expert academic researcher. Provide a concise summary of this research paper.

Paper Content:
{content}

Provide a structured summary with:
1. **Main Topic**: What is this paper about?
2. **Key Findings**: 3-5 bullet points of the most important results
3. **Methods Used**: Brief description of methodology 
4. **Significance**: Why does this research matter?

Keep each section concise but informative.
""",
            
            'section_based': """
You are an expert academic researcher. Analyze each section of this research paper separately.

Paper Sections:
{sections}

For each section provided, give a clear bullet-point summary. Format as:

**Abstract/Summary:**
• Key point 1
• Key point 2

**Introduction:**
• Key point 1 
• Key point 2

**Methodology:**
• Key point 1
• Key point 2

**Results:**
• Key point 1
• Key point 2

**Discussion/Conclusion:**
• Key point 1
• Key point 2

Only include sections that are actually provided in the input.
""",
            
            'methods_focus': """
You are an expert in research methodology. Focus specifically on the methods and approaches used in this research.

Paper Content:
{content}

Provide a detailed analysis of:

**Research Design:**
• Study type and design
• Data collection methods
• Sample characteristics

**Analytical Methods:**
• Statistical approaches used
• Tools and software
• Validation techniques

**Strengths and Limitations:**
• Methodological strengths
• Potential limitations
• Assumptions made

Focus on the technical and methodological aspects.
""",
            
            'results_focus': """
You are an expert researcher. Focus on the results and findings of this research paper.

Paper Content:
{content}

Provide a detailed summary of:

**Primary Results:**
• Main findings (3-5 bullet points)
• Key statistics or measurements
• Significant outcomes

**Supporting Evidence:**
• Additional findings
• Data supporting main results
• Statistical significance

**Practical Implications:**
• Real-world applications
• Impact on the field
• Future research directions

Be specific about numerical results and statistical significance where available.
"""
        }
    
    def summarize(self, 
                 content: Union[str, Dict], 
                 summary_type: str = "comprehensive",
                 custom_prompt: Optional[str] = None,
                 max_tokens: int = 2000) -> Dict:
        """
        Generate a summary of the research paper content.
        
        Args:
            content: Paper content (string) or processed content (dict)
            summary_type: Type of summary ("comprehensive", "quick", "section_based", "methods_focus", "results_focus")
            custom_prompt: Custom prompt template (overrides summary_type)
            max_tokens: Maximum tokens for the response
            
        Returns:
            Dict containing the summary and metadata
        """
        try:
            # Prepare content for summarization
            if isinstance(content, dict):
                # Use processed content
                text_content = content.get('processed_text', content.get('raw_text', ''))
                sections = content.get('sections', {})
                
                if summary_type == "section_based" and sections:
                    # Format sections for section-based summary
                    formatted_sections = self._format_sections_for_prompt(sections)
                    prompt_content = formatted_sections
                else:
                    prompt_content = text_content
            else:
                # Use raw text content
                prompt_content = str(content)
                sections = {}
            
            # Check content length
            if len(prompt_content.strip()) < 100:
                return {
                    'success': False,
                    'error': 'Content too short for meaningful summarization',
                    'summary': {},
                    'metadata': {'summary_type': summary_type}
                }
            
            # Select prompt template
            if custom_prompt:
                prompt_template = custom_prompt
            elif summary_type in self.prompts:
                prompt_template = self.prompts[summary_type]
            else:
                prompt_template = self.prompts['comprehensive']
            
            # Format prompt
            if summary_type == "section_based" and sections:
                formatted_prompt = prompt_template.format(sections=prompt_content)
            else:
                formatted_prompt = prompt_template.format(content=prompt_content)
            
            # Truncate content if too long (approximately 3000 words = 4000 tokens)
            if len(formatted_prompt) > 12000:  # Conservative limit
                truncated_content = prompt_content[:8000] + "\n\n[Content truncated for length]"
                if summary_type == "section_based":
                    formatted_prompt = prompt_template.format(sections=truncated_content)
                else:
                    formatted_prompt = prompt_template.format(content=truncated_content)
            
            # Make API call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert academic researcher and scientific writer specializing in analyzing and summarizing research papers."
                    },
                    {
                        "role": "user", 
                        "content": formatted_prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=0.3  # Lower temperature for more consistent summaries
            )
            
            # Extract summary from response
            summary_text = response.choices[0].message.content
            
            # Parse JSON if it's comprehensive summary
            if summary_type == "comprehensive":
                try:
                    # Try to extract JSON from the response
                    summary_dict = self._extract_json_from_response(summary_text)
                except:
                    # If JSON parsing fails, return as text
                    summary_dict = {'text_summary': summary_text}
            else:
                summary_dict = {'text_summary': summary_text}
            
            # Prepare metadata
            metadata = {
                'summary_type': summary_type,
                'model_used': self.model,
                'tokens_used': response.usage.total_tokens,
                'prompt_tokens': response.usage.prompt_tokens,
                'completion_tokens': response.usage.completion_tokens
            }
            
            return {
                'success': True,
                'summary': summary_dict,
                'metadata': metadata
            }
            
        except Exception as e:
            error_message = str(e)
            error_code = getattr(e, 'code', None) if hasattr(e, 'code') else None
            
            # Format error message with code if available
            formatted_error = f'Error code: {error_code} - {error_message}' if error_code else error_message
            
            return {
                'success': False,
                'error': f'Summarization failed: {formatted_error}',
                'summary': {},
                'metadata': {'summary_type': summary_type, 'error_code': error_code}
            }
    
    def generate_multiple_summaries(self, content: Union[str, Dict]) -> Dict:
        """
        Generate multiple types of summaries for comprehensive analysis.
        
        Args:
            content: Paper content to summarize
            
        Returns:
            Dict containing multiple summary types
        """
        summary_types = ['comprehensive', 'quick', 'methods_focus', 'results_focus']
        results = {}
        
        for summary_type in summary_types:
            result = self.summarize(content, summary_type=summary_type)
            results[summary_type] = result
        
        # Add section-based summary if sections are available
        if isinstance(content, dict) and content.get('sections'):
            section_result = self.summarize(content, summary_type='section_based')
            results['section_based'] = section_result
        
        return results
    
    def _format_sections_for_prompt(self, sections: Dict[str, str]) -> str:
        """Format sections dictionary for inclusion in prompts."""
        formatted = []
        
        section_order = ['abstract', 'introduction', 'methodology', 'methods', 'results', 'discussion', 'conclusion']
        
        # Add sections in preferred order
        for section_name in section_order:
            if section_name in sections and sections[section_name].strip():
                formatted.append(f"**{section_name.title()}:**\n{sections[section_name]}\n")
        
        # Add any remaining sections
        for section_name, content in sections.items():
            if section_name not in section_order and content.strip():
                formatted.append(f"**{section_name.title()}:**\n{content}\n")
        
        return '\n'.join(formatted)
    
    def _extract_json_from_response(self, response_text: str) -> Dict:
        """Extract JSON from GPT response text."""
        # Try to find JSON in the response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = response_text[start_idx:end_idx+1]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
        
        # If JSON extraction fails, return as text
        return {'text_summary': response_text}
    
    def get_available_models(self) -> List[str]:
        """Get list of available OpenAI models for summarization."""
        return [
            "gpt-4o-mini",
            "gpt-4o", 
            "gpt-4-turbo",
            "gpt-3.5-turbo"
        ]
    
    def estimate_cost(self, content_length: int, summary_type: str = "comprehensive") -> Dict:
        """
        Estimate the cost of summarization based on content length.
        
        Args:
            content_length: Length of content in characters
            summary_type: Type of summary to generate
            
        Returns:
            Dict with cost estimation
        """
        # Rough token estimation (4 characters ≈ 1 token)
        estimated_tokens = content_length // 4
        
        # Add tokens for prompt template
        prompt_tokens = {
            'comprehensive': 400,
            'quick': 200,
            'section_based': 300,
            'methods_focus': 250,
            'results_focus': 250
        }
        
        input_tokens = estimated_tokens + prompt_tokens.get(summary_type, 300)
        output_tokens = 500  # Estimated output tokens
        
        # Pricing (approximate, as of 2024)
        pricing = {
            'gpt-4o-mini': {'input': 0.00015, 'output': 0.0006},  # per 1K tokens
            'gpt-4o': {'input': 0.005, 'output': 0.015},
            'gpt-4-turbo': {'input': 0.01, 'output': 0.03},
            'gpt-3.5-turbo': {'input': 0.001, 'output': 0.002}
        }
        
        model_pricing = pricing.get(self.model, pricing['gpt-4o-mini'])
        
        estimated_cost = (
            (input_tokens / 1000) * model_pricing['input'] +
            (output_tokens / 1000) * model_pricing['output']
        )
        
        return {
            'estimated_input_tokens': input_tokens,
            'estimated_output_tokens': output_tokens,
            'estimated_cost_usd': round(estimated_cost, 4),
            'model': self.model
        }


# Convenience function for direct usage
def summarize_research_paper(content: Union[str, Dict], 
                           summary_type: str = "comprehensive",
                           api_key: Optional[str] = None) -> Dict:
    """
    Convenience function to summarize a research paper.
    
    Args:
        content: Paper content to summarize
        summary_type: Type of summary to generate
        api_key: OpenAI API key
        
    Returns:
        Dict containing the summary and metadata
    """
    summarizer = ResearchSummarizer(api_key=api_key)
    return summarizer.summarize(content, summary_type=summary_type)