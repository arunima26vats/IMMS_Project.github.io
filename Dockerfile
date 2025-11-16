# Dockerfile
# Use a slim Python image for smaller size
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# === FIX: INSTALL NATIVE DEPENDENCIES FOR OPENCV ===
# The 'slim' image is missing native libraries required by opencv-python (cv2).
# libgl1 provides libGL.so.1, fixing the 'No such file or directory' error.
# libglib2.0-0 provides libgthread-2.0.so.0, often also required by cv2.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# =================================================

# Copy requirements file and install dependencies
# This creates a layer that can be cached if requirements don't change
COPY requirment.txt .
RUN pip install --no-cache-dir -r requirment.txt

# Copy all your application files (app.py, logic_*.py, config.py, templates/, etc.)
COPY . .

# Set environment variables (optional, better defined in docker-compose)
ENV FLASK_APP=app.py

# Expose the port your application runs on (e.g., if using Flask default or 8080)
EXPOSE 8080 

# Command to run the application
CMD ["python", "app.py"]