FROM python:3.12.3-slim

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY reproduce.py /app/reproduce.py

ENTRYPOINT ["python", "/app/reproduce.py"]
CMD ["--out-dir", "/app/repro_outputs", "--workers", "2"]
