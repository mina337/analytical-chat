#!/bin/sh
# Hugging Face passes the Space secret CONFIG_TOML as an environment variable; the app itself only reads config.toml.
set -e
if [ -n "$CONFIG_TOML" ] && [ ! -f config.toml ]; then
    printf '%s\n' "$CONFIG_TOML" > config.toml
fi
# APP=datachat_app.py serves the generic data chat instead of Atlas.
exec python -m streamlit run "${APP:-app.py}" \
    --server.port "${PORT:-7860}" \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
