# Build after: python deploy.py --export
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src src
COPY configs configs
COPY deploy.py .
COPY deploy_bundle deploy_bundle
EXPOSE 8000
CMD ["python", "deploy.py", "--bundle", "deploy_bundle", "--host", "0.0.0.0"]
