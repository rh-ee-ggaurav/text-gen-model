# OCI artifact containing the fine-tuned DistilGPT2 model files.
#
# This is NOT a server image — it only packages the model weights,
# tokenizer, and config. vLLM downloads these files from the
# registry at startup using the storageUri in the InferenceService.
#  1. Server image — contains the actual running software (like vLLM) that starts up, listens on a port, and handles API requests. RHOAI already
#     provides this as the built-in vLLM serving runtime. We don't need to build it.
#  2. Model image (what we're building) — just a "storage box" containing the model files (weights, tokenizer, config). It doesn't run anything.
#     vLLM downloads the files from this image at startup and loads them into memory.

 # Think of it like this:
 # - Server image = the restaurant kitchen (cooks and serves food)
 # - Model image = the grocery delivery (just the ingredients)
# Same pattern as the RHOAI course (serving-modelregistry lab).
#
# Build and push:
#   podman build -t quay.io/USERNAME/distilgpt2-finetuned:v1 .
#   podman push quay.io/USERNAME/distilgpt2-finetuned:v1
#
FROM registry.access.redhat.com/ubi9/ubi-minimal:latest
COPY models/distilgpt2 /models
RUN chmod -R a=rX /models
