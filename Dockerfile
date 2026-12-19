FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "redis>=5" "langgraph-checkpoint-postgres>=2" "psycopg[binary]>=3.2"
COPY . .
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "clinical_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
# As an A2A agent instead:  docker run -p 9000:8000 <image> uvicorn clinical_agent.a2a_server:app --host 0.0.0.0 --port 8000
