ARG BASE_IMAGE=python:3.12.16-slim
FROM ${BASE_IMAGE}
COPY tools/requirements.txt /tmp/detector-requirements.txt
RUN pip install --no-cache-dir -r /tmp/detector-requirements.txt
COPY tools/prepare_models.py /opt/tmd-export/tools/prepare_models.py
ENTRYPOINT ["python", "/opt/tmd-export/tools/prepare_models.py"]
