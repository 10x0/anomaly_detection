FROM python:3.9-slim-buster

WORKDIR /app

# Install core scientific and messaging libraries
RUN pip install --no-cache-dir numpy pandas scikit-learn paho-mqtt

COPY main.py .

# Ensure standard output streams directly to Docker logs
ENV PYTHONUNBUFFERED=1

CMD ["python", "main.py"]