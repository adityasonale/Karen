import os
import shutil
from modules.speech_recognition_module import Listen
from settings import INPUT_MODE
from llm.prompts import addressed
from utils.logger import get_logger

logger = get_logger(__name__)

class CLIInterface:
    def __init__(self, container):
        self.config = container.config
        self.speaker = container.speaker
        self.is_awake = True
        self.assistant = container.assistant
        # The CLI can't tell who is speaking yet, so run() gets no speaker_id
        # (the default speaker); fixed replies address that same profile.
        self.speaker_profile = container.profiles.get().as_state()

    def _get_input(self) -> str:
        if INPUT_MODE == "text":
            return input("User: ")
        return Listen()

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
                # Per-query try/except: a tool error or unexpected exception
                # anywhere in handling this one query is caught here and the
                # loop continues — it must not kill the whole CLI session.
                # KeyboardInterrupt is a BaseException, not Exception, so it
                # isn't caught here and still exits the loop via the outer try.
                try:
                    query = self._get_input()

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
                        result = self.assistant.run(query, thread_id="session-001")

                        # Human-in-the-loop: assistant.run() paused on an interrupt —
                        # show the question, resume with the user's answer. Loop,
                        # because the resumed run may pause again (e.g. LLM asks twice).
                        while result["pending"]:
                            print(f"Karen: {result['question']}")
                            answer = self._get_input()
                            if not answer:
                                continue
                            result = self.assistant.run(answer, thread_id="session-001")

                        response = result["response"]
                        route = result["route"]
                        # The graph only returns text; speaking is this interface's job.
                        # Conversation replies are spoken (Speaker.speak also prints);
                        # action results are printed.
                        if response:
                            if self.speaker and route == "conversation":
                                self.speaker.speak(response)
                            else:
                                print(f"Karen: {response}")

                except Exception as e:
                    logger.error("Error handling query: %s", e, exc_info=True)
                    print("Karen: " + addressed("Tool call failed{addr}.", self.speaker_profile))

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")

        finally:
            self._cleanup_session()  # Runs once — on break, exception, or Ctrl+C
