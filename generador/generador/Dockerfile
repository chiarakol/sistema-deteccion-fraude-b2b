FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
# Estado no persistido: la reproducibilidad es por SEED, no por checkpoint.
CMD ["python", "-m", "src.main"]
