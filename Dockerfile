FROM python:3.13-slim
# One thread per request: ten candidates are too few to split between cores.
ENV OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src src
RUN pip install --no-cache-dir '.[local,serve]' && useradd --create-home app
USER app
# The models and passages are mounted, so a new threshold needs no new image.
VOLUME /app/artifacts
EXPOSE 8000
HEALTHCHECK --start-period=60s --interval=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "--factory", "semcache.service:from_environment", "--host", "0.0.0.0"]
