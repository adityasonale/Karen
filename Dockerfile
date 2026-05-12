# Use official python image
FROM python:3.10

WORKDIR /karen

RUN pip install --upgrade pip setuptools

COPY requirements.docker.txt .
RUN pip install --no-cache-dir --trusted-host pypi.org --trusted-host files.pythonhosted.org --trusted-host download.pytorch.org -r requirements.docker.txt

# Copy project files
COPY . .

# Expose FastAPI default port
EXPOSE 8000

# Run the app with uvicorn
CMD ["python", "main.py", "--mode", "api"]