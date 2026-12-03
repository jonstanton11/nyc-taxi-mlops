FROM python:3.12-slim
RUN pip install --no-cache-dir mlflow psycopg2-binary boto3
COPY start.py /start.py
EXPOSE 5000
CMD ["python", "/start.py"]
