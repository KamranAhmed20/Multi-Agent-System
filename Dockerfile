FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY agents.py .
COPY memory.py .
COPY utils.py .

RUN mkdir -p outputs

CMD ["python", "main.py"]
