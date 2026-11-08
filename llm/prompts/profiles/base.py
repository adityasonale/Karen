"""
PromptProfile: how one model family wants its prompts.

Two layers make a prompt model-specific, and they live apart:

- The chat template (the model's special tokens, e.g. Qwen's <|im_start|>) is
  applied by llama-server from the GGUF's own Jinja template (llm-server starts
  it with --jinja). Karen sends plain {role, content} messages and never sees
  tokens, so it must not wrap prompts in a template itself.
- The prompt profile (this file) is what Karen controls: where instructions
  sit and which request switches a model understands. Smaller models follow
  the instructions nearest the query, so a profile can append a one-line
  reminder after it; models differ in how thinking is switched on and off.

What to say (persona, rules, agent list) stays in the prompt files and is
shared by every profile. The system message is never changed per call, so it
stays identical from turn to turn and llama-server keeps reusing it from its
prompt cache.

To add a model family: subclass PromptProfile in a new module here, register
it in profiles/__init__.py, and set config.yaml llm.prompt_profile.
"""


class PromptProfile:
    name = "base"

    # role → one line appended to the user message, after the query.
    reminders: dict[str, str] = {}

    def messages(self, role: str, system: str, user: str) -> list[tuple[str, str]]:
        """(role, content) pairs for one plain call: router, supervisor, conversation, memory_extraction."""
        reminder = self.reminders.get(role)
        if reminder:
            user = f"{user.rstrip()}\n\n{reminder}"
        return [("system", system), ("user", user)]

    def request_extras(self, role: str, thinking: bool) -> dict:
        """Extra fields for the request body (sent as ChatOpenAI's extra_body). None by default."""
        return {}
