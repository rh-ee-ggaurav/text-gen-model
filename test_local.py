#!/usr/bin/env python3
#
# Test the DistilGPT2 model running locally on http://localhost:8080.
# Sends requests to the /v1/chat/completions endpoint (OpenAI format).
#
# Usage:
#   python test_local.py        # run with default test prompts
#   python test_local.py -i     # interactive mode — type your own prompts
#

import argparse
import sys

import requests


SERVER_URL = "http://localhost:8080"


def test_generation(prompt, max_tokens=100):
    payload = {
        "model": "distilgpt2",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }

    try:
        response = requests.post(
            f"{SERVER_URL}/v1/chat/completions",
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()

        content = result["choices"][0]["message"]["content"]
        usage = result["usage"]

        print(f"Prompt:     {prompt}")
        print(f"Response:   {content[:200]}")
        print(f"Tokens:     {usage['prompt_tokens']} prompt + "
              f"{usage['completion_tokens']} completion = "
              f"{usage['total_tokens']} total")
        print("-" * 60)
        return content
    except requests.exceptions.ConnectionError:
        print(f"ERROR: Cannot connect to {SERVER_URL}. Is the server running?")
        print("Start it with: python server.py")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Test text generation model")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Interactive mode")
    args = parser.parse_args()

    if args.interactive:
        print("Interactive mode (type 'quit' to exit)")
        print("=" * 60)
        while True:
            try:
                prompt = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prompt.lower() in ("quit", "exit", "q"):
                break
            if prompt:
                test_generation(prompt)
    else:
        test_prompts = [
            "Hello, how are you today?",
            "What is machine learning?",
            "Tell me about OpenShift.",
        ]
        print("Testing DistilGPT2 text generation model")
        print("=" * 60)
        for prompt in test_prompts:
            test_generation(prompt)


if __name__ == "__main__":
    main()
