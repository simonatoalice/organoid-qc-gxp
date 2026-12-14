FROM python:3.12-slim

ENV POETRY_VIRTUALENVS_CREATE=false \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
RUN pip install --no-cache-dir 'poetry==2.5.1'
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root --no-interaction

COPY src ./src
RUN poetry install --only-root --no-interaction
COPY config.json ./
COPY artifacts/models/AB_fusion/weights.pt artifacts/models/AB_fusion/preprocess.json ./artifacts/models/AB_fusion/

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "organoid_portfolio.api:app", "--host", "0.0.0.0", "--port", "8000"]
