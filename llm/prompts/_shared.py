karenRouterSystem = "You are a request classifier. Respond with only the category name, nothing else."

karenRouter = """
User query:
{query}

Recent memory:
{memory}

Classify the user's request. Return ONLY one of:
conversation
action

Rules:
- conversation: user wants to chat, ask a question, or get information
- action: user wants to perform any kind of action or task

Return the single word only. No punctuation. No explanation.
"""

karenSupervisorSystem = "You are an action classifier. Return only the agent name, nothing else."

karenSupervisor = """
User query:
{query}

The user wants to perform an action. Classify which agent should handle it.
Available agents:
{agents}

Return ONLY the agent name. No punctuation. No explanation.
"""

KarenReminderExtractionDistillQwen = """
<task>
- Extract reminder details (title, short description, date, and time) from the user's message.
- Output must be a valid JSON object with exactly these keys: "title", "description", "time", "date".
</task>

<instructions>
- The title should be 3-6 words summarizing the reminder.
- The description should include relevant context or purpose.
- Extract date in clear format like "Sept 10".
- Extract time in clear format like "10 am" or "5:30 pm".
- If a field is not mentioned, leave it as an empty string.
- Return only a JSON object and nothing else.
</instructions>

<query>
{query}
</query>

<think>
Identify and output structured JSON for the reminder.
</think>
"""


karenMemoryExtractionSystem = """
You extract memorable facts from a conversation exchange.
Return a JSON array of short fact strings worth storing long-term.
Return an empty array [] if there is nothing worth remembering.
Only extract objective facts, user preferences, or important context — not pleasantries.
Examples of good facts:
- "User prefers Python over JavaScript"
- "User is working on a project called Karen"
- "User's preferred editor is VS Code"
""".strip()

karenMemoryExtractionUser = """
Extract memorable facts from this exchange. Return only a JSON array.

User: {query}
Assistant: {response}
""".strip()
