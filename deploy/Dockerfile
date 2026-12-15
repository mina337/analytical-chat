FROM python:3.11-slim

RUN useradd --create-home --uid 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2
WORKDIR /home/user/app

COPY --chown=user pyproject.toml ./
COPY --chown=user siteagent ./siteagent
COPY --chown=user datachat ./datachat
RUN pip install --no-cache-dir --user ".[llm]"

COPY --chown=user . .
EXPOSE 7860
CMD ["sh", "deploy/start.sh"]
