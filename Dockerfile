# ROCm + PyTorch base image from AMD.
# See https://hub.docker.com/r/rocm/pytorch for available tags.
FROM rocm/pytorch:latest

WORKDIR /app

# Copy dependency manifest first for better layer caching
COPY requirements.txt .

# torch is already provided by the rocm/pytorch base image, so install the rest.
RUN pip install --no-cache-dir transformers accelerate sentencepiece huggingface-hub

COPY . .

# Default command: verify ROCm sees the GPU
CMD ["python", "src/check_rocm.py"]
