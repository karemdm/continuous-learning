- The app runs with Docker: a Dockerfile and a compose.yaml (data in a named volume, port on the loopback of
  the host only), and each release publishes the image to GHCR. `serve --host 0.0.0.0` listens on all
  interfaces, for use inside a container.
