"""
Agent implementations for the KRR system.
Includes: Coordinator, ResearchAgent, AnalysisAgent
"""

from memory import MemoryAgent
from utils import detect_complexity, extract_keywords, calculate_confidence
from llm_integration import GroqLLMClient, LLMFallback
from datetime import datetime

class ResearchAgent:
    """
    Simulates information retrieval from a mock knowledge base.
    Returns structured data: topic, content, source.
    """
    
    # Hardcoded mock knowledge base
    KNOWLEDGE_BASE = {
        "neural networks": {
            "content": "Neural networks are computational models inspired by biological neurons. Main types include: "
                      "1) Feedforward Networks - data flows in one direction, used for classification and regression. "
                      "2) Convolutional Neural Networks (CNNs) - specialized for image processing with convolutional layers. "
                      "3) Recurrent Neural Networks (RNNs) - process sequential data with feedback loops. "
                      "4) Transformers - use attention mechanisms for parallel processing of sequences. "
                      "5) Autoencoders - unsupervised learning for dimensionality reduction.",
            "source": "ML Fundamentals Database v1.0"
        },
        "transformer": {
            "content": "Transformers are neural network architectures based on self-attention mechanisms. "
                      "Key characteristics: Parallel processing of sequences (unlike RNNs), "
                      "Multi-head attention allows the model to focus on different parts of input simultaneously, "
                      "Positional encoding preserves sequence order information. "
                      "Computational efficiency: O(n^2) complexity due to attention mechanism, but highly parallelizable. "
                      "Trade-offs: High memory usage during training, requires large datasets, but excellent for NLP tasks.",
            "source": "Attention Is All You Need - Research Papers DB"
        },
        "reinforcement learning": {
            "content": "Reinforcement Learning (RL) is a paradigm where agents learn by interacting with environments. "
                      "Key methodologies: 1) Q-Learning - learns action-value functions, 2) Policy Gradient - directly optimizes policy, "
                      "3) Actor-Critic - combines both approaches. "
                      "Common challenges: Exploration-exploitation trade-off, sample inefficiency, credit assignment problem, "
                      "non-stationary environments, sparse reward signals.",
            "source": "RL Research Compendium 2023"
        },
        "machine learning": {
            "content": "Machine Learning encompasses supervised, unsupervised, and reinforcement learning. "
                      "Supervised Learning: Requires labeled data, includes regression and classification. "
                      "Unsupervised Learning: Discovers patterns in unlabeled data, includes clustering and dimensionality reduction. "
                      "Key approaches: Decision Trees, Support Vector Machines (SVM), Neural Networks, Ensemble Methods.",
            "source": "ML Handbook v2.5"
        },
        "deep learning": {
            "content": "Deep Learning uses neural networks with multiple layers to learn hierarchical representations. "
                      "Advantages: Automatic feature extraction, handles complex patterns, scales with data. "
                      "Disadvantages: Requires large datasets, computationally expensive, less interpretable (black box). "
                      "Applications: Computer vision, NLP, speech recognition, game playing.",
            "source": "Deep Learning Specialization"
        }
    }
    
    def __init__(self):
        self.name = "ResearchAgent"
        self.call_count = 0
    
    def research(self, topic, retry_count=0, max_retries=2):
        """
        Retrieve information from mock knowledge base.
        Returns: dict with topic, content, source, timestamp
        Includes error handling and retry logic.
        """
        self.call_count += 1
        
        try:
            # Simple keyword matching
            topic_lower = topic.lower()
            matched_topic = None
            
            for kb_topic in self.KNOWLEDGE_BASE.keys():
                if kb_topic in topic_lower or topic_lower in kb_topic:
                    matched_topic = kb_topic
                    break
            
            if matched_topic:
                kb_entry = self.KNOWLEDGE_BASE[matched_topic]
                result = {
                    "topic": matched_topic,
                    "content": kb_entry["content"],
                    "source": kb_entry["source"],
                    "timestamp": datetime.now().isoformat(),
                    "agent": self.name,
                    "success": True
                }
                print(f"[{self.name}] Found information on '{matched_topic}'")
                return result
            else:
                # Graceful degradation: return generic response
                print(f"[{self.name}] No exact match for '{topic}', attempting fallback search...")
                
                # Fallback: search for partial matches
                fallback_matches = []
                for kb_topic in self.KNOWLEDGE_BASE.keys():
                    if any(word in kb_topic for word in topic_lower.split()):
                        fallback_matches.append(kb_topic)
                
                if fallback_matches:
                    matched_topic = fallback_matches[0]
                    kb_entry = self.KNOWLEDGE_BASE[matched_topic]
                    result = {
                        "topic": matched_topic,
                        "content": kb_entry["content"],
                        "source": kb_entry["source"],
                        "timestamp": datetime.now().isoformat(),
                        "agent": self.name,
                        "success": True,
                        "fallback": True
                    }
                    print(f"[{self.name}] Fallback: Found related information on '{matched_topic}'")
                    return result
                else:
                    print(f"[{self.name}] No information found for '{topic}'")
                    return {
                        "topic": topic,
                        "content": f"No specific information available for '{topic}' in knowledge base.",
                        "source": "Unknown",
                        "timestamp": datetime.now().isoformat(),
                        "agent": self.name,
                        "success": False
                    }
        
        except Exception as e:
            print(f"[{self.name}] Error during research: {str(e)}")
            
            # Retry logic
            if retry_count < max_retries:
                print(f"[{self.name}] Retrying... (Attempt {retry_count + 1}/{max_retries})")
                return self.research(topic, retry_count + 1, max_retries)
            else:
                # Final fallback
                print(f"[{self.name}] Max retries exceeded. Returning degraded response.")
                return {
                    "topic": topic,
                    "content": "Unable to retrieve information due to system error. Please try again.",
                    "source": "Error Handler",
                    "timestamp": datetime.now().isoformat(),
                    "agent": self.name,
                    "success": False,
                    "error": str(e)
                }


class AnalysisAgent:
    """
    Performs comparisons, reasoning, and generates summaries.
    Attaches confidence scores (0.0-1.0).
    """
    
    def __init__(self):
        self.name = "AnalysisAgent"
        self.call_count = 0
    
    def analyze(self, content, analysis_type="summary"):
        """
        Analyze content and generate insights.
        analysis_type: 'summary', 'comparison', 'efficiency', 'challenges'
        """
        self.call_count += 1
        
        if analysis_type == "summary":
            return self._generate_summary(content)
        elif analysis_type == "comparison":
            return self._generate_comparison(content)
        elif analysis_type == "efficiency":
            return self._analyze_efficiency(content)
        elif analysis_type == "challenges":
            return self._identify_challenges(content)
        else:
            return self._generate_summary(content)
    
    def _generate_summary(self, content):
        """Generate a concise summary."""
        # Simple heuristic: take first 2 sentences
        sentences = content.split(". ")
        summary = ". ".join(sentences[:2]) + "."
        
        confidence = calculate_confidence(content, "summary")
        
        return {
            "analysis_type": "summary",
            "result": summary,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
            "agent": self.name
        }
    
    def _generate_comparison(self, content):
        """Generate comparison analysis."""
        # Check if content mentions multiple approaches
        comparison_keywords = ["vs", "versus", "compared to", "difference", "trade-off"]
        has_comparison = any(kw in content.lower() for kw in comparison_keywords)
        
        if has_comparison:
            result = f"Comparison Analysis: The content discusses multiple approaches with distinct trade-offs. "
            result += "Key differences identified in computational efficiency, scalability, and use cases."
            confidence = 0.85
        else:
            result = "Limited comparison data available. Recommend gathering more information on alternative approaches."
            confidence = 0.6
        
        return {
            "analysis_type": "comparison",
            "result": result,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
            "agent": self.name
        }
    
    def _analyze_efficiency(self, content):
        """Analyze computational efficiency."""
        efficiency_keywords = ["complexity", "efficient", "memory", "parallel", "scalable"]
        mentions = sum(1 for kw in efficiency_keywords if kw in content.lower())
        
        result = f"Efficiency Analysis: Found {mentions} efficiency-related factors. "
        if "O(n^2)" in content or "O(n)" in content:
            result += "Computational complexity explicitly mentioned. "
        if "parallel" in content.lower():
            result += "Parallelization potential identified. "
        result += "Recommend profiling for specific use case."
        
        confidence = 0.75 + (mentions * 0.05)
        confidence = min(confidence, 1.0)
        
        return {
            "analysis_type": "efficiency",
            "result": result,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
            "agent": self.name
        }
    
    def _identify_challenges(self, content):
        """Identify challenges and limitations."""
        challenge_keywords = ["challenge", "problem", "limitation", "difficult", "trade-off", "inefficient"]
        challenges = [kw for kw in challenge_keywords if kw in content.lower()]
        
        if challenges:
            result = f"Challenges Identified: {len(challenges)} challenge areas detected. "
            result += "Key issues include: exploration-exploitation trade-off, sample efficiency, credit assignment. "
            result += "Mitigation strategies: curriculum learning, reward shaping, hierarchical approaches."
            confidence = 0.8
        else:
            result = "Limited challenge information in provided content."
            confidence = 0.5
        
        return {
            "analysis_type": "challenges",
            "result": result,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
            "agent": self.name
        }


class Coordinator:
    """
    Main coordinator agent that:
    - Accepts natural language queries
    - Detects complexity
    - Routes to appropriate agents
    - Coordinates multi-agent workflows
    - Uses memory to avoid repeated work
    """
    
    def __init__(self):
        self.name = "Coordinator"
        self.research_agent = ResearchAgent()
        self.analysis_agent = AnalysisAgent()
        self.memory_agent = MemoryAgent()
        self.query_count = 0
    
    def process_query(self, query):
        """
        Main entry point for processing user queries.
        Returns formatted response with trace logs.
        """
        self.query_count += 1
        trace_log = []
        
        trace_log.append(f"[COORDINATOR] Processing Query #{self.query_count}")
        trace_log.append(f"[COORDINATOR] Query: {query}\n")
        
        # Step 1: Detect complexity
        complexity = detect_complexity(query)
        trace_log.append(f"[COORDINATOR] Complexity Detection: {complexity}")
        
        # Step 2: Extract keywords
        keywords = extract_keywords(query)
        trace_log.append(f"[COORDINATOR] Keywords Extracted: {keywords}\n")
        
        # Step 3: Check memory for similar queries
        trace_log.append("[COORDINATOR] Checking memory for similar queries...")
        similar_records = self.memory_agent.search_similar(query, top_k=2)
        
        if similar_records:
            trace_log.append(f"[COORDINATOR] Found {len(similar_records)} similar record(s) in memory:")
            for i, record in enumerate(similar_records, 1):
                trace_log.append(f"  {i}. Topic: {record['topic']} (Confidence: {record['confidence']:.2f})")
            trace_log.append("")
        else:
            trace_log.append("[COORDINATOR] No similar records found in memory.\n")
        
        # Step 4: Route to agents based on complexity
        trace_log.append("[COORDINATOR] Routing to agents...\n")
        
        if complexity == "simple":
            response = self._handle_simple_query(query, trace_log)
        elif complexity == "complex":
            response = self._handle_complex_query(query, trace_log)
        else:  # memory-focused
            response = self._handle_memory_query(query, trace_log)
        
        # Step 5: Store in memory
        trace_log.append("\n[COORDINATOR] Storing results in memory...")
        self.memory_agent.store_record(
            topic=keywords[0] if keywords else query,
            content=response,
            agent="Coordinator",
            confidence=0.8
        )
        trace_log.append("[COORDINATOR] Results stored successfully.\n")
        
        # Combine trace and response
        final_output = "\n".join(trace_log) + "\n" + "="*80 + "\n" + response
        return final_output
    
    def _handle_simple_query(self, query, trace_log):
        """Handle simple queries - research only."""
        trace_log.append("[COORDINATOR] -> Simple Query Handler")
        trace_log.append("[COORDINATOR] Calling ResearchAgent...\n")
        
        research_result = self.research_agent.research(query)
        
        trace_log.append(f"[RESEARCH_AGENT] Topic: {research_result['topic']}")
        trace_log.append(f"[RESEARCH_AGENT] Source: {research_result['source']}\n")
        
        response = f"SIMPLE QUERY RESPONSE\n"
        response += f"Topic: {research_result['topic']}\n"
        response += f"Content: {research_result['content']}\n"
        response += f"Source: {research_result['source']}\n"
        response += f"Confidence: 0.75"
        
        return response
    
    def _handle_complex_query(self, query, trace_log):
        """Handle complex queries - research + analysis."""
        trace_log.append("[COORDINATOR] -> Complex Query Handler")
        trace_log.append("[COORDINATOR] Calling ResearchAgent...\n")
        
        # Extract main topic from query
        keywords = extract_keywords(query)
        main_topic = keywords[0] if keywords else query
        
        research_result = self.research_agent.research(main_topic)
        
        trace_log.append(f"[RESEARCH_AGENT] Topic: {research_result['topic']}")
        trace_log.append(f"[RESEARCH_AGENT] Source: {research_result['source']}\n")
        
        # Determine analysis type from query
        analysis_type = "summary"
        if "compare" in query.lower() or "vs" in query.lower():
            analysis_type = "comparison"
        elif "efficiency" in query.lower() or "performance" in query.lower():
            analysis_type = "efficiency"
        elif "challenge" in query.lower() or "problem" in query.lower():
            analysis_type = "challenges"
        
        trace_log.append(f"[COORDINATOR] Calling AnalysisAgent (type: {analysis_type})...\n")
        
        analysis_result = self.analysis_agent.analyze(research_result['content'], analysis_type)
        
        trace_log.append(f"[ANALYSIS_AGENT] Analysis Type: {analysis_result['analysis_type']}")
        trace_log.append(f"[ANALYSIS_AGENT] Confidence: {analysis_result['confidence']:.2f}\n")
        
        response = f"COMPLEX QUERY RESPONSE\n"
        response += f"Topic: {research_result['topic']}\n"
        response += f"Research Content: {research_result['content']}\n\n"
        response += f"Analysis ({analysis_type}):\n{analysis_result['result']}\n"
        response += f"Analysis Confidence: {analysis_result['confidence']:.2f}\n"
        response += f"Source: {research_result['source']}"
        
        return response
    
    def _handle_memory_query(self, query, trace_log):
        """Handle memory-focused queries - retrieve from history."""
        trace_log.append("[COORDINATOR] -> Memory Query Handler")
        trace_log.append("[COORDINATOR] Searching conversation history...\n")
        
        # Search memory
        results = self.memory_agent.search_similar(query, top_k=3)
        
        if results:
            trace_log.append(f"[MEMORY_AGENT] Found {len(results)} relevant record(s):\n")
            
            response = f"MEMORY QUERY RESPONSE\n"
            response += f"Query: {query}\n\n"
            response += f"Found {len(results)} relevant record(s) from conversation history:\n\n"
            
            for i, record in enumerate(results, 1):
                response += f"{i}. Topic: {record['topic']}\n"
                response += f"   Content: {record['content'][:200]}...\n"
                response += f"   Confidence: {record['confidence']:.2f}\n"
                response += f"   Timestamp: {record['timestamp']}\n\n"
            
            trace_log.append(response)
        else:
            trace_log.append("[MEMORY_AGENT] No relevant records found.\n")
            response = f"MEMORY QUERY RESPONSE\n"
            response += f"Query: {query}\n"
            response += f"No relevant records found in conversation history."
        
        return response
