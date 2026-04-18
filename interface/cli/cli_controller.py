
class CLIInterface:
    def __init__(self, container):
        self.config = container.config
        self.speaker = container.speaker
        self.is_awake = True
        
        # CLI builds its own graph (no mode parameter needed)
        self.graph = container.assistant.graph

    def run(self):

        print("💻 Karen CLI Online...")

        while True:
            try:
                # query = Listen()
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

                # Exit condition
                elif self.is_awake and query.lower() in ['exit', 'quit']:
                    print("Exiting Karen...")
                    # Speak("Goodbye Sir...")
                    break
                
                # Generating Response
                if self.is_awake:
                    self.graph.invoke(
                        config={"thread_id": "session-001"},
                        input={"query": query}
                    )

            except Exception as e:
                print(f"Error: {e}")