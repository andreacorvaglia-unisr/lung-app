# Phase 7 of GUIDE.md: the app as a Docker image.
# The image contains everything the app needs: Linux, Python, the packages of uv.lock, app.py, model.py and
# lung_segmenter.pth. Any computer with Docker runs it in the same way.
#   build:  docker build -t lung-app .
#   run:    docker run -p 8501:8501 lung-app      then open http://localhost:8501

# The starting point: a small Linux with Python 3.12 and uv already installed
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# The folder inside the image where the app lives
WORKDIR /app

# The packages first, from the same uv.lock as your laptop and Streamlit Community Cloud.
# Docker reuses this layer as long as pyproject.toml and uv.lock do not change.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked

# Then the app and your model (.dockerignore leaves out .venv, pretrained/ and solution/)
COPY . .

# Streamlit listens on port 8501
EXPOSE 8501

# The command that runs when a container starts from the image
CMD ["uv", "run", "--no-sync", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
