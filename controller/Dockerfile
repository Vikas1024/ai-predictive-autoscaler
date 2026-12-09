FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY controller/requirements.txt /app/controller/requirements.txt
RUN pip install --no-cache-dir -r /app/controller/requirements.txt

COPY controller/ /app/controller/
COPY models/multi_horizon/v5_run_001/ /app/models/multi_horizon/v5_run_001/

USER 10001:10001

CMD ["python", "-m", "controller.predictive.runner"]
