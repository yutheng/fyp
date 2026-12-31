# Dockerfile — one image for the AI controller AND the dashboard.
#   docker compose up controller    -> python3 deploy.py
#   docker compose up dashboard     -> python3 dashboard.py
#
# Mininet is NOT containerised: it needs direct access to the host's
# kernel networking, so it stays on the VM (in a real network it would be
# replaced by physical switches anyway).
# Python version: use the SAME as on your VM (`python3 --version`),
# e.g.  docker compose build --build-arg PYTHON_VERSION=3.12
ARG PYTHON_VERSION=3.10
FROM python:${PYTHON_VERSION}-slim

# torch version: the SAME as on your VM (`pip show torch`), so the trained
# models load exactly as they do now
ARG TORCH_VERSION=2.11.0

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# newer pip: the base image's pip mis-handles some package names on the
# PyTorch index (jinja2 / typing_extensions)
RUN pip install --upgrade pip

# CPU-only torch (the controller only runs inference; no GPU needed): the
# "+cpu" build from the PyTorch index; its dependencies from normal PyPI
RUN pip install "torch==${TORCH_VERSION}+cpu" \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple

COPY requirements.txt .
RUN pip install -r requirements.txt

# project code (models/, knowledge/ and results/ are MOUNTED at run time,
# not baked in — so retraining or new runs need no rebuild)
COPY *.py dashboard.html ./

# deploy.py by default; the dashboard service overrides this
CMD ["python3", "deploy.py"]
