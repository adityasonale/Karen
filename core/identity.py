"""
Who Karen is talking to.

Interfaces decide *who* is speaking and pass a speaker id to
VirtualAssistant.run(). The CLI always passes the default today; a voice-
recognition layer, Discord user ids or API keys can map to ids later. This
module turns that id into a Profile, which goes into graph state
(state["speaker"]) and from there into every system prompt.

Profiles come from config (`profiles`, `default_speaker`). Real names belong
in config.local.yaml, which is gitignored.

An id with no profile becomes a guest. Karen must never treat an
unrecognised speaker as the owner.
"""
from dataclasses import asdict, dataclass

from utils.logger import get_logger

logger = get_logger(__name__)

RELATIONSHIPS = ("owner", "family", "guest")


@dataclass(frozen=True)
class Profile:
    id: str
    name: str | None
    relationship: str          # one of RELATIONSHIPS

    def as_state(self) -> dict:
        """Plain dict for GraphState (checkpointed)."""
        return asdict(self)


class ProfileDirectory:

    def __init__(self, profiles: dict[str, Profile], default_id: str):
        if default_id not in profiles:
            raise ValueError(f"default_speaker '{default_id}' has no entry under profiles")
        self._profiles = profiles
        self.default_id = default_id

    @classmethod
    def from_config(cls, config: dict) -> "ProfileDirectory":
        raw = config.get("profiles") or {"owner": {"name": None, "relationship": "owner"}}
        profiles = {}
        for profile_id, entry in raw.items():
            entry = entry or {}
            relationship = entry.get("relationship", "guest")
            if relationship not in RELATIONSHIPS:
                raise ValueError(
                    f"profiles.{profile_id}.relationship is '{relationship}'; expected one of {RELATIONSHIPS}"
                )
            profiles[profile_id] = Profile(id=profile_id, name=entry.get("name"), relationship=relationship)
        return cls(profiles, config.get("default_speaker", "owner"))

    def get(self, speaker_id: str | None = None) -> Profile:
        """The speaker's profile: the default when no id is given, a guest when the id is unknown."""
        if speaker_id is None:
            return self._profiles[self.default_id]
        profile = self._profiles.get(speaker_id)
        if profile is None:
            logger.info("Unknown speaker '%s' — treating as a guest", speaker_id)
            return Profile(id=speaker_id, name=None, relationship="guest")
        return profile
