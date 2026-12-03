# Minimal runtime image for nano-bench profile emulation (TD-018).
# Nothing is baked in except libgomp: the llama.cpp build, models, datasets and the
# nano-bench binary are bind-mounted read-only by profile-run.sh. The container network
# cannot reach the Ubuntu mirrors on the reference host, so libgomp is copied from the
# host (same base: Ubuntu 24.04) instead of apt-get. Base pinned by digest.
FROM ubuntu:24.04@sha256:261d8cb462e9e7dba34577fd5e443220b1d9cc650157958bbab4523a5c5124e2
COPY libgomp.so.1 /usr/lib/x86_64-linux-gnu/libgomp.so.1
