"""
Main entry point for the KRR Multi-Agent Chat System.
Runs 5 hardcoded test scenarios and logs outputs.
Includes optional Groq LLM integration with graceful fallback.
"""

from agents import Coordinator
from memory import MemoryAgent
from llm_integration import GroqLLMClient, LLMFallback
import os
from datetime import datetime

# Create outputs directory if it doesn't exist
os.makedirs("outputs", exist_ok=True)

def log_to_file(filename, content):
    """Helper to save output to file."""
    filepath = os.path.join("outputs", filename)
    with open(filepath, "w") as f:
        f.write(content)
    print(f"\n[SAVED] Output saved to {filepath}")

def print_llm_status():
    """Print LLM integration status."""
    llm_client = GroqLLMClient()
    is_available = llm_client.is_available()
    
    print("\n" + "="*80)
    print("LLM INTEGRATION STATUS")
    print("="*80)
    
    if is_available:
        print("✓ Groq LLM is AVAILABLE and ENABLED")
        print(f"  Model: {llm_client.model}")
        print("  Features: Task decomposition, complexity analysis, summarization")
    else:
        print("✗ Groq LLM is UNAVAILABLE - Using rule-based fallback")
        print("  Reason: API unreachable or disabled")
        print("  Fallback: Rule-based complexity detection and task routing")
    
    print("="*80 + "\n")

def run_test_scenario(scenario_num, query, output_filename):
    """Run a single test scenario."""
    print(f"\n{'='*80}")
    print(f"SCENARIO {scenario_num}: {query}")
    print(f"{'='*80}\n")
    
    coordinator = Coordinator()
    response = coordinator.process_query(query)
    
    # Log to console
    print(response)
    
    # Save to file
    log_to_file(output_filename, response)
    
    return response

def main():
    """Run all 5 test scenarios."""
    print("\n" + "="*80)
    print("KRR MULTI-AGENT CHAT SYSTEM - TEST SCENARIOS")
    print("="*80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Check LLM status
    print_llm_status()
    
    # Scenario 1: Simple query
    run_test_scenario(
        1,
        "What are the main types of neural networks?",
        "simple_query.txt"
    )
    
    # Scenario 2: Complex multi-step query
    run_test_scenario(
        2,
        "Research transformer architectures, analyze their computational efficiency, and summarize key trade-offs.",
        "complex_query.txt"
    )
    
    # Scenario 3: Memory test (recall earlier discussion)
    run_test_scenario(
        3,
        "What did we discuss about neural networks earlier?",
        "memory_test.txt"
    )
    
    # Scenario 4: Multi-step research and analysis
    run_test_scenario(
        4,
        "Find recent papers on reinforcement learning, analyze their methodologies, and identify common challenges.",
        "multi_step.txt"
    )
    
    # Scenario 5: Collaborative reasoning
    run_test_scenario(
        5,
        "Compare two machine-learning approaches and recommend which is better for our use case.",
        "collaborative.txt"
    )
    
    print("\n" + "="*80)
    print("ALL SCENARIOS COMPLETED")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")
    
    # Print LLM statistics
    llm_client = GroqLLMClient()
    stats = llm_client.get_statistics()
    
    print("\nLLM USAGE STATISTICS:")
    print(f"  Total API Calls: {stats['total_calls']}")
    print(f"  Successful Calls: {stats['successful_calls']}")
    print(f"  Failed Calls: {stats['failed_calls']}")
    print(f"  Success Rate: {stats['success_rate']:.1%}")
    print(f"  Model: {stats['model']}")
    print(f"  Enabled: {stats['enabled']}\n")

if __name__ == "__main__":
    main()
