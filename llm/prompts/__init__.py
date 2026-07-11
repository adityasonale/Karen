from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema

from settings import ACTIVE_PERSONALITY, INTERNAL_CAPABILITIES, EXTERNAL_SYSTEMS
from . import _karen, _friday, _eve
from ._shared import (
    KarenReminderExtractionDistillQwen,
    karenReminderExtractionSystem,
    karenMemoryExtractionSystem,
    karenMemoryExtractionUser,
    karenRouterSystem,
    karenRouter,
    karenSupervisorSystem,
    karenSupervisor,
    karenKnownSystems,
)

# (system_prompt, user_conversation_template, user_context_template)
GROQ_PERSONALITY_TEMPLATES: dict = {
    "karen":  (_karen.system,  _karen.user_conversation,  _karen.user_context),
    "friday": (_friday.system, _friday.user_conversation, _friday.user_context),
    "eve":    (_eve.system,    _eve.user_conversation,    _eve.user_context),
}

# (local_base_template, local_content_template)
LOCAL_PERSONALITY_TEMPLATES: dict = {
    "karen":  (_karen.local_base,  _karen.local_content),
    "friday": (_friday.local_base, _friday.local_content),
    "eve":    (_eve.local_base,    _eve.local_content),
}


class KarenPrompts:
    def __init__(self):
        self.response_schemas = [
            ResponseSchema(name="intent", description="The classified intent from the given list"),
        ]
        self.output_parser = StructuredOutputParser.from_response_schemas(self.response_schemas)
        self.format_instructions = self.output_parser.get_format_instructions()

        templates = LOCAL_PERSONALITY_TEMPLATES.get(ACTIVE_PERSONALITY, LOCAL_PERSONALITY_TEMPLATES["karen"])
        self._base_template, self._content_template = templates

    def get_prompt_v2(self):
        return PromptTemplate(template=self._base_template, input_variables=["query", "memory"])

    def get_content_prompt_v2(self):
        return PromptTemplate(template=self._content_template, input_variables=["query", "content", "memory"])

    def get_karen_reminder_extraction_prompt(self):
        return PromptTemplate(template=KarenReminderExtractionDistillQwen, input_variables=["query"])


class KarenProviderPrompts:
    def __init__(self, service_name: str):
        self.service_name = service_name
        templates = GROQ_PERSONALITY_TEMPLATES.get(ACTIVE_PERSONALITY, GROQ_PERSONALITY_TEMPLATES["karen"])
        system, self._conv_template, self._context_template = templates

        # Format the capability registry (settings.py) into the shared templates once
        known_systems = karenKnownSystems.format(
            internal="; ".join(INTERNAL_CAPABILITIES),
            external="\n".join(
                f"- {name}: {info['description']}. Provides: {'; '.join(info['capabilities'])}"
                for name, info in EXTERNAL_SYSTEMS.items()
            ),
        )
        self._system = system + "\n" + known_systems

        # Flattened capability list for the router's "this is an action" rule
        self._capabilities = "; ".join(
            cap for info in EXTERNAL_SYSTEMS.values() for cap in info["capabilities"]
        )

    def get_karen_prompt(self, query, memory):
        if self.service_name == "groq":
            user = self._conv_template.format(query=query, memory=memory)
            return self._system, user

        raise ValueError(f"Unsupported service: {self.service_name}")

    def get_karen_content_prompt(self, query, memory, content):
        if self.service_name == "groq":
            user = self._context_template.format(query=query, memory=memory, content=content)
            return self._system, user

        raise ValueError(f"Unsupported service: {self.service_name}")

    def get_router_prompt(self, query, memory):
        if self.service_name == "groq":
            user = karenRouter.format(query=query, memory=memory, capabilities=self._capabilities)
            return karenRouterSystem, user

        raise ValueError(f"Unsupported service: {self.service_name}")

    def get_supervisor_prompt(self, query, agents_formatted: str, memory: str = ""):
        if self.service_name == "groq":
            user = karenSupervisor.format(query=query, agents=agents_formatted, memory=memory)
            return karenSupervisorSystem, user

        raise ValueError(f"Unsupported service: {self.service_name}")

    def get_reminder_extraction_prompt(self, query):
        if self.service_name == "groq":
            return karenReminderExtractionSystem, query

        raise ValueError(f"Unsupported service: {self.service_name}")

    def get_memory_extraction_prompt(self, query, response):
        if self.service_name == "groq":
            system = karenMemoryExtractionSystem
            user = karenMemoryExtractionUser.format(query=query, response=response)
            return system, user

        raise ValueError(f"Unsupported service: {self.service_name}")
