"""
Default configuration for multi-object navigation.

This module contains default settings for the LLM/VLM server configuration.
"""

# Default vLLM server configuration for Qwen3-VL-8B-Instruct-FP8
DEFAULT_LLM_CONFIG = {
    # TODO<nav>: use local agent server when available
    "base_url": "http://localhost:8000/v1",
    "api_key": "EMPTY",  # vLLM doesn't require a real API key
    "model": "Qwen/Qwen3-VL-8B-Instruct-FP8",
}

# Server startup command reference (for documentation):
# vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 \
#   --host 0.0.0.0 \
#   --port 8000 \
#   --dtype auto \
#   --max-model-len 8192 \
#   --max-num-seqs 2 \
#   --gpu-memory-utilization 0.65


def get_default_llm_config():
    """Get the default LLM configuration dictionary."""
    return DEFAULT_LLM_CONFIG.copy()
