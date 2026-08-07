from dataclasses import dataclass

@dataclass
class Notification:
    title: str
    message: str
    severity: str
