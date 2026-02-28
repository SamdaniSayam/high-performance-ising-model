# 1. Base Image: Use a lightweight Python version
FROM python:3.10-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy the "Shopping List" first (for caching)
COPY requirements.txt .

# 4. Install dependencies
# We add build-essential for Numba compilation support
RUN apt-get update && apt-get install -y build-essential \
    && pip install --no-cache-dir -r requirements.txt \
    && rm -rf /var/lib/apt/lists/*

# 5. Copy the rest of your code
COPY . .

# 6. Expose the port Streamlit uses
EXPOSE 8501

# 7. The Command to run the app
# We configure Streamlit to run on 0.0.0.0 so it's accessible outside the container
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0"]