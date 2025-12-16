"""
Utility functions for the KRR system.
Includes complexity detection, keyword extraction, and confidence calculation.
"""

import re

def detect_complexity(query):
    """
    Perform simple rule-based complexity detection.
    
    Args:
        query (str): User query
    
    Returns:
        str: 'simple', 'complex', or 'memory'
    """
    query_lower = query.lower()
    
    # Memory-focused queries
    memory_keywords = ["earlier", "before", "previously", "did we", "what did", "recall", "remember"]
    if any(kw in query_lower for kw in memory_keywords):
        return "memory"
    
    # Complex queries - multiple actions or analysis
    complex_keywords = [
        "analyze", "compare", "research", "summarize", "identify",
        "trade-off", "efficiency", "methodology", "challenge",
        "recommend", "evaluate", "assess", "and"
    ]
    
    complex_count = sum(1 for kw in complex_keywords if kw in query_lower)
    
    if complex_count >= 2 or "and" in query_lower:
        return "complex"
    
    return "simple"


def extract_keywords(query):
    """
    Extract main keywords from query.
    
    Args:
        query (str): User query
    
    Returns:
        list: List of extracted keywords
    """
    # Remove common words
    stop_words = {
        "what", "are", "the", "is", "a", "an", "and", "or", "but",
        "in", "on", "at", "to", "for", "of", "with", "by", "from",
        "we", "did", "you", "our", "their", "this", "that", "these",
        "those", "can", "could", "would", "should", "find", "research",
        "analyze", "compare", "summarize", "identify", "recommend"
    }
    
    # Split and clean
    words = re.findall(r'\b\w+\b', query.lower())
    keywords = [w for w in words if w not in stop_words and len(w) > 2]
    
    # Remove duplicates while preserving order
    seen = set()
    unique_keywords = []
    for kw in keywords:
        if kw not in seen:
            unique_keywords.append(kw)
            seen.add(kw)
    
    return unique_keywords[:5]  # Return top 5 keywords


def calculate_confidence(content, analysis_type):
    """
    Calculate confidence score based on content characteristics.
    
    Args:
        content (str): Content to analyze
        analysis_type (str): Type of analysis
    
    Returns:
        float: Confidence score (0.0-1.0)
    """
    base_confidence = 0.5
    
    # Increase confidence based on content length
    if len(content) > 500:
        base_confidence += 0.15
    elif len(content) > 200:
        base_confidence += 0.1
    
    # Increase confidence based on specific indicators
    indicators = ["specifically", "clearly", "evidence", "research", "study", "data"]
    indicator_count = sum(1 for ind in indicators if ind in content.lower())
    base_confidence += (indicator_count * 0.05)
    
    # Decrease confidence if content is vague
    vague_words = ["maybe", "possibly", "might", "could", "unclear"]
    vague_count = sum(1 for vague in vague_words if vague in content.lower())
    base_confidence -= (vague_count * 0.1)
    
    # Clamp to [0.0, 1.0]
    return max(0.0, min(1.0, base_confidence))


def format_response(title, content, metadata=None):
    """
    Format a response with title and metadata.
    
    Args:
        title (str): Response title
        content (str): Main content
        metadata (dict): Optional metadata to include
    
    Returns:
        str: Formatted response
    """
    response = f"\n{'='*80}\n"
    response += f"{title}\n"
    response += f"{'='*80}\n\n"
    response += f"{content}\n"
    
    if metadata:
        response += f"\n{'─'*80}\n"
        response += "Metadata:\n"
        for key, value in metadata.items():
            response += f"  {key}: {value}\n"
    
    return response


def truncate_text(text, max_length=200):
    """
    Truncate text to maximum length.
    
    Args:
        text (str): Text to truncate
        max_length (int): Maximum length
    
    Returns:
        str: Truncated text with ellipsis if needed
    """
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def parse_query_intent(query):
    """
    Parse query to identify user intent.
    
    Args:
        query (str): User query
    
    Returns:
        dict: Intent information
    """
    query_lower = query.lower()
    
    intents = {
        "research": ["find", "research", "look up", "what is", "tell me about"],
        "analysis": ["analyze", "evaluate", "assess", "compare", "examine"],
        "recommendation": ["recommend", "suggest", "which is better", "should we"],
        "memory": ["earlier", "before", "previously", "recall", "remember"],
        "summary": ["summarize", "overview", "brief", "summary"]
    }
    
    detected_intents = []
    for intent_type, keywords in intents.items():
        if any(kw in query_lower for kw in keywords):
            detected_intents.append(intent_type)
    
    return {
        "primary_intent": detected_intents[0] if detected_intents else "general",
        "all_intents": detected_intents,
        "query_length": len(query),
        "is_question": query.strip().endswith("?")
    }
