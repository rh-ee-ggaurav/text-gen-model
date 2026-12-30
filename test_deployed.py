#!/usr/bin/env python3
#
# Test the DistilGPT2 model deployed on RHOAI 3.5 (OpenShift).
# Uses `oc whoami -t` to get the auth token automatically.
# Uses verify=False for self-signed TLS certificates.
#
# Usage:
#   python test_deployed.py <route_url>        # default test prompts
#   python test_deployed.py <route_url> -i     # interactive mode
#
# Example:
#   python test_deployed.py https://text-gen-model-gen-ai-demo.apps.ocp4.example.com
#

import argparse
import subprocess
import sys

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def get_token():
    try:
        result = subprocess.run(
            ["oc", "whoami", "-t"],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("WARNING: Could not get OpenShift token. Trying without auth.")
        return None


def test_generation(base_url, prompt, token=None, max_tokens=100):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload = {
        "model": "distilgpt2",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }

    url = f"{base_url}/v1/chat/completions"
    try:
        response = requests.post(url, json=payload, headers=headers,
                                 timeout=60, verify=False)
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
        print(f"ERROR: Cannot connect to {base_url}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Test deployed DistilGPT2 model on RHOAI 3.5")
    parser.add_argument("url", help="Model route URL")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="Interactive mode")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    token = get_token()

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
                test_generation(base_url, prompt, token)
    else:
        test_prompts = [
            "Hello, how are you today?",
            "What is machine learning?",
            "Tell me about OpenShift.",
        ]
        print(f"Testing deployed model at {base_url}")
        print("=" * 60)
        for prompt in test_prompts:
            test_generation(base_url, prompt, token)


if __name__ == "__main__":
    main()
