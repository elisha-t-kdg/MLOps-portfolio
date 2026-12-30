FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
RUN mkdir src && pip install --no-cache-dir .
COPY src ./src
COPY conf ./conf
ENV HF_REPO_ID=elisha-t-kdg/flower-classifier-mobilenetv2
EXPOSE 8000
CMD ["uvicorn", "flower_classifier.flower_web:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
