FROM vllm/vllm-openai:v0.23.0-x86_64-cu129

WORKDIR /app

# Install only lightweight Serverless & VLM helpers on top of official vLLM 0.23.0
RUN pip install --no-cache-dir \
    runpod==2.5.0 \
    qwen-vl-utils==0.0.14 \
    transformers==5.12.1 \
    peft \
    accelerate \
    hf-transfer \
    Pillow

ENV HF_HUB_ENABLE_HF_TRANSFER=1 \
    PYTHONUNBUFFERED=1

COPY handler.py /app/handler.py

# Override vllm-openai server entrypoint so RunPod Serverless runs our handler
ENTRYPOINT ["python3", "-u", "/app/handler.py"]
