FROM python:3.12-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends nftables libnetfilter-queue-dev gcc libc6-dev >/dev/null && pip install -q NetfilterQueue && apt-get purge -y -qq gcc >/dev/null; rm -rf /var/lib/apt/lists/*
