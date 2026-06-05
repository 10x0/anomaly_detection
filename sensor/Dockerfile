FROM python:3.9-slim-buster

WORKDIR /app

# Install lightweight dependencies
RUN pip install --no-cache-dir pandas paho-mqtt requests

COPY sensor.py .

CMD ["python", "sensor.py"]