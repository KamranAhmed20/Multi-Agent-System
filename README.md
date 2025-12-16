# KRR Multi-Agent Chat System

A minimal, student-level Knowledge Representation and Reasoning (KRR) system implementing a multi-agent chat architecture.

## Overview

This system demonstrates:
- **Rule-based complexity detection** for query routing
- **Multi-agent coordination** (Coordinator, Research, Analysis, Memory agents)
- **Vector similarity search** using TF-IDF + cosine similarity
- **Structured memory management** with conversation history
- **Explainable reasoning** with detailed trace logs

## Architecture

### Agents

1. **Coordinator (Manager)**
   - Accepts natural language queries
   - Performs rule-based complexity detection
   - Routes queries to appropriate agents
   - Coordinates multi-agent workflows
   - Uses memory to avoid repeated work

2. **ResearchAgent**
   - Retrieves information from mock knowledge base
   - Returns structured data: topic, content, source
   - Simulates information retrieval

3. **AnalysisAgent**
   - Performs comparisons and reasoning
   - Generates summaries with confidence scores
   - Supports multiple analysis types: summary, comparison, efficiency, challenges

4. **MemoryAgent**
   - Stores structured records with: topic, content, agent, confidence, timestamp
   - Maintains conversation history
   - Implements keyword search
   - Implements vector similarity using TF-IDF + cosine similarity

## Project Structure

```
krr_multi_agent/
├── main.py           # Entry point, runs 5 test scenarios
├── agents.py         # Agent implementations
├── memory.py         # Memory management with vector similarity
├── utils.py          # Utility functions
├── requirements.txt  # Python dependencies
├── README.md         # This file
├── Dockerfile        # Docker configuration
└── outputs/          # Output directory for test results
    ├── simple_query.txt
    ├── complex_query.txt
    ├── memory_test.txt
    ├── multi_step.txt
    └── collaborative.txt
```

## Installation

### Local Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run the system
python main.py
```

### Docker Setup

```bash
# Build image
docker build -t krr-system .

# Run container
docker run -v $(pwd)/outputs:/app/outputs krr-system
```

## Test Scenarios

The system runs 5 hardcoded test scenarios:

1. **Simple Query**: "What are the main types of neural networks?"
   - Complexity: Simple
   - Agents: ResearchAgent
   - Output: `simple_query.txt`

2. **Complex Query**: "Research transformer architectures, analyze their computational efficiency, and summarize key trade-offs."
   - Complexity: Complex
   - Agents: ResearchAgent → AnalysisAgent
   - Output: `complex_query.txt`

3. **Memory Test**: "What did we discuss about neural networks earlier?"
   - Complexity: Memory-focused
   - Agents: MemoryAgent (similarity search)
   - Output: `memory_test.txt`

4. **Multi-Step Query**: "Find recent papers on reinforcement learning, analyze their methodologies, and identify common challenges."
   - Complexity: Complex
   - Agents: ResearchAgent → AnalysisAgent
   - Output: `multi_step.txt`

5. **Collaborative Query**: "Compare two machine-learning approaches and recommend which is better for our use case."
   - Complexity: Complex
   - Agents: ResearchAgent → AnalysisAgent (comparison mode)
   - Output: `collaborative.txt`

## Key Features

### Rule-Based Complexity Detection

```python
def detect_complexity(query):
    # Returns: 'simple', 'complex', or 'memory'
    # Based on keyword analysis and query structure
```

### Vector Similarity Search

Uses TF-IDF vectorization + cosine similarity for semantic search:
- Lightweight implementation for educational purposes
- Stores vectors in memory only
- Similarity threshold: 0.1

### Confidence Scoring

Confidence scores (0.0-1.0) based on:
- Content length and specificity
- Presence of evidence indicators
- Vagueness of language

### Trace Logging

Each query execution includes detailed trace logs showing:
- Query processing steps
- Agent routing decisions
- Memory lookups
- Confidence scores
- Timestamps

## Example Usage

```python
from agents import Coordinator

coordinator = Coordinator()
response = coordinator.process_query("What are neural networks?")
print(response)
```

## Output Format

Each response includes:
- **Trace Log**: Step-by-step execution trace
- **Query Analysis**: Complexity detection, keywords, memory search
- **Agent Responses**: Structured output from each agent
- **Confidence Scores**: Reliability metrics
- **Timestamps**: When each step was executed

## Limitations

- Mock knowledge base (hardcoded dictionary)
- No real LLM integration
- TF-IDF vectors (not semantic embeddings)
- Single-threaded execution
- No persistent storage

## Future Enhancements

- Integration with real knowledge bases
- Semantic embeddings (sentence-transformers)
- Persistent database storage
- Async agent execution
- Web interface
- Real LLM integration

## Dependencies

- **scikit-learn**: TF-IDF vectorization and cosine similarity
- **numpy**: Numerical operations

## Author

Student-level implementation for KRR assignment.

## License

Educational use only.
