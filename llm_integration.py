"""
LLM Integration module for KRR system.
Uses Groq API for enhanced task decomposition and reasoning.
Includes graceful fallback to rule-based system if LLM is unavailable.
"""

import requests
import json
from config import GROQ_API_KEY, GROQ_MODEL, GROQ_ENABLED, LLM_TIMEOUT, LLM_TEMPERATURE, LLM_MAX_TOKENS
from datetime import datetime

class GroqLLMClient:
    """
    Client for Groq API integration.
    Provides task decomposition, complexity analysis, and reasoning.
    """
    
    def __init__(self):
        self.name = "GroqLLMClient"
        self.api_key = GROQ_API_KEY
        self.model = GROQ_MODEL
        self.base_url = "https://api.groq.com/openai/v1"
        self.enabled = GROQ_ENABLED
        self.call_count = 0
        self.success_count = 0
        self.error_count = 0
    
    def is_available(self):
        """Check if LLM is available and enabled."""
        if not self.enabled:
            print(f"[{self.name}] LLM is disabled in configuration")
            return False
        
        try:
            # Test API connectivity
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # Simple test request
            test_payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 10,
                "temperature": 0.1
            }
            
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=test_payload,
                timeout=LLM_TIMEOUT
            )
            
            if response.status_code == 200:
                print(f"[{self.name}] ✓ LLM is available and responding")
                return True
            else:
                print(f"[{self.name}] ✗ LLM returned status {response.status_code}")
                return False
        
        except Exception as e:
            print(f"[{self.name}] ✗ LLM unavailable: {str(e)}")
            return False
    
    def decompose_task(self, query):
        """
        Use LLM to decompose complex query into subtasks.
        
        Args:
            query (str): User query
        
        Returns:
            dict: Decomposed tasks or None if LLM fails
        """
        if not self.is_available():
            return None
        
        self.call_count += 1
        
        try:
            prompt = f"""Analyze this query and decompose it into subtasks:
Query: {query}

Provide a JSON response with:
1. "main_task": The primary objective
2. "subtasks": List of subtasks needed
3. "agent_sequence": Recommended agent sequence (research, analysis, memory)
4. "priority": Task priority (high/medium/low)

Example format:
{{
    "main_task": "...",
    "subtasks": ["...", "..."],
    "agent_sequence": ["research", "analysis"],
    "priority": "high"
}}

Respond ONLY with valid JSON, no additional text."""
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": LLM_MAX_TOKENS,
                "temperature": LLM_TEMPERATURE
            }
            
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=LLM_TIMEOUT
            )
            
            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                
                # Parse JSON response
                decomposition = json.loads(content)
                self.success_count += 1
                
                print(f"[{self.name}] ✓ Task decomposition successful")
                return decomposition
            else:
                print(f"[{self.name}] ✗ API error: {response.status_code}")
                self.error_count += 1
                return None
        
        except json.JSONDecodeError as e:
            print(f"[{self.name}] ✗ JSON parsing error: {str(e)}")
            self.error_count += 1
            return None
        except Exception as e:
            print(f"[{self.name}] ✗ Error during task decomposition: {str(e)}")
            self.error_count += 1
            return None
    
    def analyze_complexity(self, query):
        """
        Use LLM to analyze query complexity.
        
        Args:
            query (str): User query
        
        Returns:
            dict: Complexity analysis or None if LLM fails
        """
        if not self.is_available():
            return None
        
        self.call_count += 1
        
        try:
            prompt = f"""Analyze the complexity of this query:
Query: {query}

Provide a JSON response with:
1. "complexity_level": "simple", "moderate", or "complex"
2. "reasoning": Brief explanation
3. "required_agents": List of agents needed
4. "confidence": Confidence score (0.0-1.0)

Example format:
{{
    "complexity_level": "complex",
    "reasoning": "...",
    "required_agents": ["research", "analysis"],
    "confidence": 0.85
}}

Respond ONLY with valid JSON, no additional text."""
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": LLM_MAX_TOKENS,
                "temperature": LLM_TEMPERATURE
            }
            
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=LLM_TIMEOUT
            )
            
            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                
                # Parse JSON response
                analysis = json.loads(content)
                self.success_count += 1
                
                print(f"[{self.name}] ✓ Complexity analysis successful")
                return analysis
            else:
                print(f"[{self.name}] ✗ API error: {response.status_code}")
                self.error_count += 1
                return None
        
        except json.JSONDecodeError as e:
            print(f"[{self.name}] ✗ JSON parsing error: {str(e)}")
            self.error_count += 1
            return None
        except Exception as e:
            print(f"[{self.name}] ✗ Error during complexity analysis: {str(e)}")
            self.error_count += 1
            return None
    
    def generate_summary(self, content):
        """
        Use LLM to generate intelligent summary.
        
        Args:
            content (str): Content to summarize
        
        Returns:
            dict: Summary or None if LLM fails
        """
        if not self.is_available():
            return None
        
        self.call_count += 1
        
        try:
            prompt = f"""Summarize this content concisely:
Content: {content}

Provide a JSON response with:
1. "summary": Concise summary (1-2 sentences)
2. "key_points": List of 3-5 key points
3. "confidence": Confidence score (0.0-1.0)

Example format:
{{
    "summary": "...",
    "key_points": ["...", "..."],
    "confidence": 0.9
}}

Respond ONLY with valid JSON, no additional text."""
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": LLM_MAX_TOKENS,
                "temperature": LLM_TEMPERATURE
            }
            
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=LLM_TIMEOUT
            )
            
            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                
                # Parse JSON response
                summary = json.loads(content)
                self.success_count += 1
                
                print(f"[{self.name}] ✓ Summary generation successful")
                return summary
            else:
                print(f"[{self.name}] ✗ API error: {response.status_code}")
                self.error_count += 1
                return None
        
        except json.JSONDecodeError as e:
            print(f"[{self.name}] ✗ JSON parsing error: {str(e)}")
            self.error_count += 1
            return None
        except Exception as e:
            print(f"[{self.name}] ✗ Error during summary generation: {str(e)}")
            self.error_count += 1
            return None
    
    def get_statistics(self):
        """Get LLM usage statistics."""
        success_rate = (self.success_count / self.call_count 
                       if self.call_count > 0 else 0.0)
        
        return {
            "total_calls": self.call_count,
            "successful_calls": self.success_count,
            "failed_calls": self.error_count,
            "success_rate": success_rate,
            "enabled": self.enabled,
            "model": self.model
        }


class LLMFallback:
    """
    Fallback handler for when LLM is unavailable.
    Provides rule-based alternatives.
    """
    
    @staticmethod
    def decompose_task_fallback(query):
        """Rule-based task decomposition fallback."""
        # Simple heuristic-based decomposition
        keywords = query.lower().split()
        
        subtasks = []
        agent_sequence = []
        
        if any(word in keywords for word in ["research", "find", "look", "search"]):
            subtasks.append("Research the topic")
            agent_sequence.append("research")
        
        if any(word in keywords for word in ["analyze", "compare", "evaluate", "assess"]):
            subtasks.append("Analyze findings")
            agent_sequence.append("analysis")
        
        if any(word in keywords for word in ["earlier", "before", "previous", "recall"]):
            subtasks.append("Search memory")
            agent_sequence.append("memory")
        
        if not subtasks:
            subtasks = ["Process query"]
            agent_sequence = ["research"]
        
        return {
            "main_task": query,
            "subtasks": subtasks,
            "agent_sequence": agent_sequence,
            "priority": "medium",
            "fallback": True
        }
    
    @staticmethod
    def analyze_complexity_fallback(query):
        """Rule-based complexity analysis fallback."""
        keywords = query.lower().split()
        
        complex_indicators = ["analyze", "compare", "evaluate", "research", "and"]
        memory_indicators = ["earlier", "before", "previous", "recall", "discuss"]
        
        complex_count = sum(1 for ind in complex_indicators if ind in keywords)
        memory_count = sum(1 for ind in memory_indicators if ind in keywords)
        
        if memory_count > 0:
            complexity = "memory"
        elif complex_count >= 2:
            complexity = "complex"
        else:
            complexity = "simple"
        
        return {
            "complexity_level": complexity,
            "reasoning": "Rule-based analysis (LLM unavailable)",
            "required_agents": ["research"] if complexity == "simple" else ["research", "analysis"],
            "confidence": 0.6,
            "fallback": True
        }
