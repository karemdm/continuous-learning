# The app in a container: the server and its core packages. The models are installed by the app itself, when a
# family is installed from the interface, into an ML environment it makes inside its home folder (/data), so they
# survive a new image. Build: docker build -t continuous-learning . (compose.yaml does it too).

# the base image is pinned by digest (python:3.12-slim); a new digest comes in its own pull request
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS build
# the version of the package; the release workflow passes the version of the tag
ARG VERSION=0.0.0+docker
WORKDIR /src
COPY . .
# the build tools are pinned too (pip applies the constraints to its isolated build environment)
RUN PIP_CONSTRAINT=/src/build-constraints.txt SETUPTOOLS_SCM_PRETEND_VERSION="${VERSION}" \
    python -m pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .

FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
LABEL org.opencontainers.image.title="continuous-learning" \
      org.opencontainers.image.description="Local web platform for few-shot and continual learning" \
      org.opencontainers.image.source="https://github.com/karemdm/continuous-learning" \
      org.opencontainers.image.licenses="Apache-2.0"
# git: some model families install their packages from a pinned git commit
RUN apt-get update \
    && apt-get install --no-install-recommends -y git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /wheels /tmp/wheels
COPY constraints.txt /tmp/constraints.txt
RUN python -m pip install --no-cache-dir --disable-pip-version-check -c /tmp/constraints.txt /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels /tmp/constraints.txt
# the project licence and the third-party notices travel with the image
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md /usr/share/doc/continuous-learning/
RUN useradd --create-home --uid 1000 app \
    && mkdir /data \
    && chown app:app /data
USER app
ENV CONTINUOUS_LEARNING_HOME=/data \
    CONTINUOUS_LEARNING_PORT=8095 \
    CONTINUOUS_LEARNING_CONTAINER=1 \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8095
# the guard of the server accepts only the Host names 127.0.0.1 and localhost with its own port, and the API has
# no authentication: publish the port on the same number of the loopback of the host only (compose.yaml does;
# by hand: docker run -p 127.0.0.1:8095:8095 ...)
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:' + os.environ['CONTINUOUS_LEARNING_PORT'] + '/api/health', timeout=4)"
ENTRYPOINT ["continuous-learning"]
CMD ["serve", "--host", "0.0.0.0"]
