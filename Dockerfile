# Use official python image
FROM python:3.10

# Upgrade pip and Python packages
RUN pip install --upgrade pip setuptools

WORKDIR /app/v3

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose FastAPI default port
EXPOSE 8000

# Run the app with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]