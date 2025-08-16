import os

from langgraph.checkpoint.memory import InMemorySaver

def get_checkpointer(production: bool | None = None):
    if production is None:
        production = os.getenv("KAREN_ENV", "dev") == "prod"

    if production:
        # Placeholder: you can later plug in PostgresSaver or any other
        raise NotImplementedError("Production checkpointer not yet implemented.")
    
    # InMemorySaver: simple RAM storage (resets when app restarts)
    return InMemorySaver()