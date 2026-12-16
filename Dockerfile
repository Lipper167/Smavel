FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py ml_engine.py verification.py insights.py ./
COPY data/gapminder_2007.csv data/countries.json data/heritage.json data/advice_paths.json data/worldbank_snapshot.json ./data/
COPY static/index.html static/explore.js static/explore.css static/land.svg ./static/index.html
ENV PORT=8080
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
