import os
import shutil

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

            print(f"Session store cleared: {session_store_dir}")

        except Exception as cleanup_err:
            print(f"⚠️ Cleanup failed: {cleanup_err}")

    def run(self):
        print("💻 Karen CLI Online...")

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
                    print("Exiting Karen...")
                    break

                if self.is_awake:
                    self.graph.invoke(
                        config={"thread_id": "session-001"},
                        input={"query": query}
                    )

        except KeyboardInterrupt:
            print("\n⚠️ Interrupted by user.")

        except Exception as e:
            print(f"Error: {e}")

        finally:
            self._cleanup_session()  # Runs once — on break, exception, or Ctrl+C