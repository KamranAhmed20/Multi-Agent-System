"""
Memory module for the KRR system.
Stores structured records and implements vector similarity search using TF-IDF + cosine similarity.

NOTE: This is a lightweight vector approximation for educational purposes.
In production, use proper embedding models (e.g., sentence-transformers).
"""

from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import json

class KnowledgeBase:
    """
    Persistent store of learned facts and findings with provenance.
    Stores structured knowledge with source tracking.
    """
    
    def __init__(self):
        self.facts = []  # List of learned facts
    
    def add_fact(self, fact, source, agent, confidence, topic):
        """Store a learned fact with provenance."""
        fact_record = {
            "fact": fact,
            "source": source,
            "agent": agent,
            "confidence": confidence,
            "topic": topic,
            "timestamp": datetime.now().isoformat(),
            "verified": False
        }
        self.facts.append(fact_record)
        return fact_record
    
    def get_facts_by_topic(self, topic):
        """Retrieve facts by topic."""
        return [f for f in self.facts if f["topic"].lower() == topic.lower()]
    
    def get_facts_by_agent(self, agent):
        """Retrieve facts discovered by specific agent."""
        return [f for f in self.facts if f["agent"] == agent]
    
    def get_high_confidence_facts(self, threshold=0.7):
        """Retrieve high-confidence facts."""
        return [f for f in self.facts if f["confidence"] >= threshold]
    
    def verify_fact(self, fact_index):
        """Mark a fact as verified."""
        if 0 <= fact_index < len(self.facts):
            self.facts[fact_index]["verified"] = True
    
    def get_all_facts(self):
        """Retrieve all facts."""
        return self.facts


class AgentStateMemory:
    """
    Tracks what each agent learned and accomplished per task.
    Maintains agent performance metrics and learning history.
    """
    
    def __init__(self):
        self.agent_states = {}  # {agent_name: {tasks: [], performance: {}}}
    
    def record_task(self, agent_name, task, result, success, confidence):
        """Record a task executed by an agent."""
        if agent_name not in self.agent_states:
            self.agent_states[agent_name] = {
                "tasks": [],
                "total_tasks": 0,
                "successful_tasks": 0,
                "avg_confidence": 0.0,
                "last_updated": None
            }
        
        state = self.agent_states[agent_name]
        state["tasks"].append({
            "task": task,
            "result": result,
            "success": success,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat()
        })
        
        state["total_tasks"] += 1
        if success:
            state["successful_tasks"] += 1
        
        # Update average confidence
        confidences = [t["confidence"] for t in state["tasks"]]
        state["avg_confidence"] = np.mean(confidences)
        state["last_updated"] = datetime.now().isoformat()
    
    def get_agent_performance(self, agent_name):
        """Get performance metrics for an agent."""
        if agent_name not in self.agent_states:
            return None
        
        state = self.agent_states[agent_name]
        success_rate = (state["successful_tasks"] / state["total_tasks"] 
                       if state["total_tasks"] > 0 else 0.0)
        
        return {
            "agent": agent_name,
            "total_tasks": state["total_tasks"],
            "successful_tasks": state["successful_tasks"],
            "success_rate": success_rate,
            "avg_confidence": state["avg_confidence"],
            "last_updated": state["last_updated"]
        }
    
    def get_agent_history(self, agent_name, limit=10):
        """Get recent task history for an agent."""
        if agent_name not in self.agent_states:
            return []
        return self.agent_states[agent_name]["tasks"][-limit:]
    
    def get_all_agent_states(self):
        """Get all agent states."""
        return self.agent_states


class MemoryAgent:
    """
    Manages conversation history and structured knowledge records.
    Implements keyword search and TF-IDF vector similarity.
    Includes Knowledge Base and Agent State Memory layers.
    """
    
    def __init__(self):
        self.name = "MemoryAgent"
        self.records = []  # List of stored records (conversation history)
        self.knowledge_base = KnowledgeBase()  # Persistent facts
        self.agent_state_memory = AgentStateMemory()  # Agent performance tracking
        self.vectorizer = TfidfVectorizer(
            max_features=100,
            stop_words='english',
            lowercase=True,
            min_df=1
        )
        self.vectors = None  # TF-IDF vectors for all records
        self.is_fitted = False
    
    def store_record(self, topic, content, agent, confidence):
        """
        Store a structured record in memory.
        
        Args:
            topic (str): Main topic of the record
            content (str): Full content/response
            agent (str): Which agent created this record
            confidence (float): Confidence score (0.0-1.0)
        """
        record = {
            "topic": topic,
            "content": content,
            "agent": agent,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat()
        }
        
        self.records.append(record)
        print(f"[{self.name}] Stored record: Topic='{topic}', Agent='{agent}', Confidence={confidence:.2f}")
        
        # Refit vectorizer with all records
        self._update_vectors()
    
    def _update_vectors(self):
        """
        Update TF-IDF vectors for all records.
        This is called after each new record is stored.
        """
        if len(self.records) == 0:
            self.vectors = None
            self.is_fitted = False
            return
        
        # Extract all content for vectorization
        texts = [record["content"] for record in self.records]
        
        try:
            # Fit and transform
            self.vectors = self.vectorizer.fit_transform(texts)
            self.is_fitted = True
        except Exception as e:
            print(f"[{self.name}] Error updating vectors: {e}")
            self.vectors = None
            self.is_fitted = False
    
    def search_similar(self, query, top_k=3):
        """
        Search for similar records using TF-IDF + cosine similarity.
        
        Args:
            query (str): Search query
            top_k (int): Number of top results to return
        
        Returns:
            list: Top-k similar records sorted by similarity score
        """
        if not self.is_fitted or len(self.records) == 0:
            return []
        
        try:
            # Vectorize query
            query_vector = self.vectorizer.transform([query])
            
            # Compute cosine similarity
            similarities = cosine_similarity(query_vector, self.vectors)[0]
            
            # Get top-k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            # Filter by minimum similarity threshold (0.1)
            results = []
            for idx in top_indices:
                if similarities[idx] > 0.1:
                    record = self.records[idx].copy()
                    record["similarity_score"] = float(similarities[idx])
                    results.append(record)
            
            return results
        
        except Exception as e:
            print(f"[{self.name}] Error during similarity search: {e}")
            return []
    
    def keyword_search(self, keyword):
        """
        Simple keyword-based search.
        
        Args:
            keyword (str): Keyword to search for
        
        Returns:
            list: Records containing the keyword
        """
        keyword_lower = keyword.lower()
        results = []
        
        for record in self.records:
            if (keyword_lower in record["topic"].lower() or 
                keyword_lower in record["content"].lower()):
                results.append(record)
        
        return results
    
    def get_conversation_history(self):
        """
        Retrieve full conversation history.
        
        Returns:
            list: All stored records
        """
        return self.records
    
    def get_record_by_topic(self, topic):
        """
        Retrieve records by exact topic match.
        
        Args:
            topic (str): Topic to search for
        
        Returns:
            list: Records matching the topic
        """
        return [r for r in self.records if r["topic"].lower() == topic.lower()]
    
    def clear_memory(self):
        """Clear all stored records."""
        self.records = []
        self.vectors = None
        self.is_fitted = False
        print(f"[{self.name}] Memory cleared.")
    
    def get_statistics(self):
        """
        Get memory statistics.
        
        Returns:
            dict: Statistics about stored records
        """
        if not self.records:
            return {
                "total_records": 0,
                "unique_topics": 0,
                "agents_used": [],
                "avg_confidence": 0.0
            }
        
        topics = set(r["topic"] for r in self.records)
        agents = set(r["agent"] for r in self.records)
        avg_conf = np.mean([r["confidence"] for r in self.records])
        
        return {
            "total_records": len(self.records),
            "unique_topics": len(topics),
            "agents_used": list(agents),
            "avg_confidence": float(avg_conf)
        }
    
    def print_memory_summary(self):
        """Print a summary of stored memory."""
        stats = self.get_statistics()
        print(f"\n[{self.name}] Memory Summary:")
        print(f"  Total Records: {stats['total_records']}")
        print(f"  Unique Topics: {stats['unique_topics']}")
        print(f"  Agents Used: {', '.join(stats['agents_used'])}")
        print(f"  Average Confidence: {stats['avg_confidence']:.2f}\n")
