FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /app
RUN groupadd -g 10001 echoapp && useradd -u 10001 -g echoapp -M echoapp \
    && install -d -m 0700 -o echoapp -g echoapp /data

FROM base AS api
COPY docker/requirements-api.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt && python -m pip check
COPY echoshift/*.py ./echoshift/
COPY echoshift/api/*.py ./echoshift/api/
USER 10001:10001
EXPOSE 8000
CMD ["python","-m","uvicorn","echoshift.api.app:create_app","--factory","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log","--ws","none"]

FROM base AS ui
COPY docker/requirements-ui.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt && python -m pip check
COPY echoshift/__init__.py ./echoshift/
COPY echoshift/ui/*.py echoshift/ui/style.css ./echoshift/ui/
COPY .streamlit/config.toml ./.streamlit/
USER 10001:10001
EXPOSE 8501
CMD ["python","-m","streamlit","run","echoshift/ui/app.py","--server.address=0.0.0.0","--server.port=8501"]
