FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && apt-get clean
COPY requirements.txt /opt/overlay/requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: -r /opt/overlay/requirements.txt \
    python-dateutil==2.9.0.post0 six==1.17.0 tzdata==2026.2 \
    && python -c 'import cv2, numpy, pandas'
WORKDIR /workspace
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
