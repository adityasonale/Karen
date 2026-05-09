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

KarenIntentGateRecognitionDistillQwen = """
<task>
Decide whether the user query requests performing an action or only seeks information.
Rules:
- If the user asks to DO something → action
- If the user asks to EXPLAIN, DEFINE, or CLARIFY → non-action
- Use memory only for disambiguation
- Return ONLY one word

Output:
action
or
non-action
</task>

<query>
{query}
</query>

<memory>
{memory}
</memory>

<think>
Analyze the query and memory internally.
Decide whether the user intends to perform an action or only seek information.
</think>
"""

karenIntentGate = """
Memory:
{memory}

User query:
{query}

Decide if the user is asking to PERFORM an ACTION or is only asking for INFORMATION.
Return strictly one of:
action
non-action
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
