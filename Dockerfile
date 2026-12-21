FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IMGSTD_WEIGHTS_DIR=/root/.imgstd/weights

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY imgstd_project ./imgstd_project

RUN pip install --no-cache-dir .

# Optional: pre-cache Pure-ONNX weights at build time with:
#   docker build --build-arg PREFETCH_WEIGHTS=1 -t vidstd .
ARG PREFETCH_WEIGHTS=0
RUN if [ "$PREFETCH_WEIGHTS" = "1" ]; then vidstd setup; fi

WORKDIR /workspace
ENV IMGSTD_SANDBOX_ROOT=/workspace

ENTRYPOINT ["vidstd"]
CMD ["--help"]
