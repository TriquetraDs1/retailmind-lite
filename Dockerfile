# Docker packs the app with the exact Python and libraries it needs, so it runs the same anywhere.
# Build:  docker build -t retailmind .
# Run:    docker run --env-file .env -p 8501:8501 retailmind     then open http://localhost:8501
FROM python:3.12-slim
WORKDIR /app

# XGBoost and PyTorch need this system library.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Libraries first: Docker reuses this slow step when only our code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as an ordinary user, not as administrator.
RUN useradd --create-home appuser
USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
