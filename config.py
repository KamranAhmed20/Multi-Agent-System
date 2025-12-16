"""
Configuration file for KRR system.
Includes API keys and system settings.
"""
import os

# Groq API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "mixtral-8x7b-32768"  # Fast and capable model
GROQ_ENABLED = True  # Set to False to disable LLM

# System Settings
MAX_RETRIES = 2
SIMILARITY_THRESHOLD = 0.1
TF_IDF_MAX_FEATURES = 100
CONFIDENCE_THRESHOLD = 0.5

# LLM Settings
LLM_TIMEOUT = 10  # seconds
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 500
