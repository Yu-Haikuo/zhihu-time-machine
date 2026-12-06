# syntax=docker/dockerfile:1

FROM scratch AS zhihu-cli-amd64
ADD --checksum=sha256:969e433d42cd6c6132628da417a335d6590f54703932621911532893b18bbcaa \
    https://developer-cdn.zhihu.com/zhihu-cli/releases/stable/cli/0.7.0/zhihu-cli-0.7.0-linux-amd64.tar.gz /zhihu-cli.tar.gz

FROM scratch AS zhihu-cli-arm64
ADD --checksum=sha256:04e22658af16356039afe3dadc2fa6e9d565e3fe69a202a5cacd123644a3d9f6 \
    https://developer-cdn.zhihu.com/zhihu-cli/releases/stable/cli/0.7.0/zhihu-cli-0.7.0-linux-arm64.tar.gz /zhihu-cli.tar.gz

FROM zhihu-cli-${TARGETARCH} AS zhihu-cli-release

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN --mount=type=bind,from=zhihu-cli-release,source=/zhihu-cli.tar.gz,target=/tmp/zhihu-cli.tar.gz \
    tar -xOzf /tmp/zhihu-cli.tar.gz zhihu-cli > /usr/local/bin/zhihu-cli \
    && chmod 0755 /usr/local/bin/zhihu-cli \
    && zhihu-cli version

COPY backend/requirements.txt backend/requirements.txt
RUN python -m pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ backend/
COPY frontend/ frontend/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
