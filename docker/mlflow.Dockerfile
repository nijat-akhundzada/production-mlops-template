FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ARG MLFLOW_VERSION=3.15.1
RUN uv pip install --system \
    "mlflow==${MLFLOW_VERSION}" \
    "boto3>=1.35,<2" \
    "psycopg2-binary>=2.9,<3"

EXPOSE 5000
ENTRYPOINT ["mlflow", "server"]
