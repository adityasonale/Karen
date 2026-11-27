import os

# .env has Argus keys; tests must not send traces there.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
