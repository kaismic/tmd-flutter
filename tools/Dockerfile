ARG BASE_IMAGE=python:3.12.16-slim
FROM ${BASE_IMAGE}
ARG REQUIREMENTS_FILE=tools/requirements.txt
COPY ${REQUIREMENTS_FILE} /tmp/detector-requirements.txt
RUN pip install --no-cache-dir -r /tmp/detector-requirements.txt
COPY tools/prepare_models.py /opt/tmd-export/tools/prepare_models.py
ENTRYPOINT ["python", "/opt/tmd-export/tools/prepare_models.py"]
