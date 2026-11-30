# Minimal runtime image for Phase 0 resource-limited measurements.
# llama.cpp CPU build and models are bind-mounted from ~/.cache/jafari-nano (not baked in).
# The container network has no access to Ubuntu mirrors, so libgomp is copied from the
# host (same base: Ubuntu 24.04) instead of apt-get. Build context: docker-ctx/.
FROM ubuntu:24.04
COPY libgomp.so.1 /usr/lib/x86_64-linux-gnu/libgomp.so.1
