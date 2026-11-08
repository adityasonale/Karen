"""
Prompt profiles by name; config.yaml llm.prompt_profile picks one (see base.py).
"""
from .base import PromptProfile
from .qwen3 import Qwen3Profile

PROFILES: dict[str, type[PromptProfile]] = {
    PromptProfile.name: PromptProfile,
    Qwen3Profile.name: Qwen3Profile,
}


def get_profile(name: str | None) -> PromptProfile:
    profile = PROFILES.get(name or PromptProfile.name)
    if profile is None:
        raise ValueError(f"Unknown llm.prompt_profile '{name}'. Known: {sorted(PROFILES)}")
    return profile()
