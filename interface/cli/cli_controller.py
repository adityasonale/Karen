import os
import shutil
from utils.logger import get_logger
from langgraph.types import Command

logger = get_logger(__name__)

class CLIInterface:
    def __init__(self, container):
        self.config = container.config
        self.speaker = container.speaker
        self.is_awake = True
        
        # CLI builds its own graph (no mode parameter needed)
        self.graph = container.assistant.graph

    def _cleanup_session(self):
        """Delete all contents of the session store directory."""
        session_store_dir = "session_store"  # adjust path if needed
        
        try:
            if not os.path.exists(session_store_dir):
                return

            for item in os.listdir(session_store_dir):
                item_path = os.path.join(session_store_dir, item)
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.remove(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)

            logger.debug("Session store cleared: %s", session_store_dir)

        except Exception as cleanup_err:
            logger.warning("Session store cleanup failed: %s", cleanup_err)

    def run(self):
        logger.info("Karen CLI Online.")

        try:
            while True:
                query = input("User: ")

                if query == "":
                    continue

                elif query.lower() in self.config['wakeup_commands']:
                    self.is_awake = True
                    self.speaker.speak("Now awake!")
                    continue

                elif query.lower() in self.config['sleep_commands']:
                    self.is_awake = False
                    self.speaker.speak("Going to sleep")

                elif self.is_awake and query.lower() in ['exit', 'quit']:
                    logger.info("Exiting Karen.")
                    break

                if self.is_awake:
                    config={"configurable": {"thread_id": "session-001", "recursion_limit": 10}}
                    result = self.graph.invoke(
                        input={"query": query},
                        config=config,
                    )

                    # Human-in-the-loop: graph paused on interrupt() — show the
                    # question, resume with the user's answer. Loop, because the
                    # resumed run may pause again (e.g. user edits, LLM retries).
                    while result.get("__interrupt__"):
                        payload = result["__interrupt__"][0].value
                        print(f"Karen: {payload.get('question', 'Approve this action? (yes/no)')}")
                        answer = input("User: ")
                        result = self.graph.invoke(Command(resume=answer), config=config)

                    response = result.get("response")
                    route = result.get("route", "conversation")
                    # Conversation responses are printed by Speaker.speak().
                    # Action responses (reminders etc.) never go through speak_node,
                    # so the CLI must print them directly.
                    if response and (not self.speaker or route in ("reminder", "action", "research", "general_action", "mcp_status", "email", "music")):
                        print(f"Karen: {response}")

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")

        except Exception as e:
            logger.error("Unhandled error in CLI loop: %s", e, exc_info=True)

        finally:
            self._cleanup_session()  # Runs once — on break, exception, or Ctrl+C