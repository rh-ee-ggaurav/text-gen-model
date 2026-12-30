#!/usr/bin/env python3
#
# FastAPI server wrapping DistilGPT2 in an OpenAI-compatible REST API.
# Exposes POST /v1/chat/completions — the same format used by ChatGPT,
# so any client that speaks OpenAI protocol can talk to this server.
#
# CORS is enabled so the frontend (served on a different OpenShift Route)
# can call this API directly from the browser.
#
# Uses PyTorch CPU-only — no GPU required.
#

import os
import time
import uuid

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
import uvicorn

# Model path: /mnt/models/distilgpt2 inside the container (baked into image)
MODEL_PATH = os.getenv("MODEL_PATH", "/mnt/models/distilgpt2")
PORT = int(os.getenv("PORT", "8080"))

app = FastAPI(title="DistilGPT2 Text Generation API")

# CORS middleware: allows the frontend on a different Route/domain to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # allow all origins (for demo purposes)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and tokenizer once at startup (takes a few seconds)
print(f"Loading model from {MODEL_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
model.eval()  # inference mode: disables dropout, saves memory

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

param_count = sum(p.numel() for p in model.parameters())
print(f"Model loaded: {param_count / 1e6:.1f}M parameters (CPU)")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "distilgpt2"
    messages: list[Message] = []
    max_tokens: int = Field(default=100, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


# OpenAI-compatible chat completions endpoint
@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest):
    # Convert chat messages into a single text prompt for the model
    prompt = "\n".join(f"{m.role}: {m.content}" for m in request.messages)
    prompt += "\nassistant:"

    # Tokenize: convert text to numbers the model understands
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

    # Generate new tokens (autoregressive: one token at a time)
    with torch.no_grad():  # no gradient computation needed for inference
        if request.temperature == 0:
            # Greedy decoding: always pick the most likely token (deterministic)
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        else:
            # Sampling: pick tokens based on probability (creative/varied output)
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=True,
                top_p=0.95,  # nucleus sampling: only consider top 95% probable tokens
                pad_token_id=tokenizer.eos_token_id,
            )

    # Decode: convert generated token numbers back to text
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response_text = generated[len(prompt):].strip()

    prompt_tokens = inputs["input_ids"].shape[1]
    completion_tokens = outputs.shape[1] - prompt_tokens

    # Return in OpenAI response format (same structure as ChatGPT API)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# Health check endpoint (used by the frontend to verify connectivity)
@app.get("/health")
def health():
    return {"status": "healthy"}


# List available models (OpenAI-compatible)
@app.get("/v1/models")
def list_models():
    return {
        "data": [{"id": "distilgpt2", "object": "model", "owned_by": "huggingface"}]
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
