# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies for OpenCV and Tesseract
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    libtesseract-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code into the container at /app
COPY . .

# Fix Windows paths in data.yaml for Linux/Docker environment
RUN sed -i 's|C:\\_UHK\\Uhk.Fim.RelayML\\dataset|/app/dataset|g' /app/dataset/train/merged_yolo/data.yaml && \
    sed -i 's|\\|/|g' /app/dataset/train/merged_yolo/data.yaml

# Set environment variables
ENV PYTHONPATH=/app/src:/app

# Default: train YOLO nano model
CMD ["python", "src/run.py", "train", "--model", "yolo", "--variant", "n"]
