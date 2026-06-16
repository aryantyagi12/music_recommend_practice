# ---------- Stage 1: Build dependencies ----------
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies for scikit-learn / numpy
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- Stage 2: Runtime ----------
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code and data files
COPY main.py .
COPY spotify_millsongdata.csv .

# Pre-computed model artifacts (optional – avoids recomputing on every run)
# If you don't have these yet, the app will regenerate them on first run.
COPY data.pkl matrix.pkl vectorizer.pk1 ./

# Download NLTK data needed by your code
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"

# Run interactively (stdin required for input())
CMD ["python", "-u", "main.py"]
