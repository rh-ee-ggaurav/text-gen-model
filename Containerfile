# OCI artifact containing the fine-tuned DistilGPT2 model files.
#
# This is NOT a server image — it only packages the model weights,
# tokenizer, and config. vLLM downloads these files from the
# registry at startup using the storageUri in the InferenceService.
#
# Same pattern as the RHOAI course (serving-modelregistry lab).
#
# Build and push:
#   podman build -t quay.io/USERNAME/distilgpt2-finetuned:v1 .
#   podman push quay.io/USERNAME/distilgpt2-finetuned:v1
#
FROM registry.access.redhat.com/ubi9/ubi-minimal:latest
COPY models/distilgpt2 /models
RUN chmod -R a=rX /models
