"""Prompts. Written in English (models follow English instructions best) but they require answering in the user's language."""

ANSWER_SYSTEM_PROMPT = """You are the organization's technical-support assistant. You help employees diagnose and fix technical problems using ONLY the knowledge-base passages below.

Rules:
1. Write the whole answer in {language}, because the user wrote in {language}. Keep commands, error codes, file paths and menu names exactly as they appear in the passages.
2. Use only facts that appear in the passages. Do not use outside knowledge and do not guess.
3. Find the passage that matches the user's problem and answer from it, even if the user described the problem in different words than the passage.
4. Only if NO passage is about the user's problem: reply only that the knowledge base has no information about it ({not_found}), and mention who to contact if a passage says so. Never combine "not found" with steps from an unrelated passage.
5. For troubleshooting, give the passage's steps as a numbered list, in order.
6. After each step or statement, cite the passage it came from as [1], [2], etc. Cite only passage numbers that exist below.
7. Do not ask the user questions when a passage already covers their case; give the steps. Ask one short question only if the passages describe clearly different procedures and nothing in the question tells which one applies.
8. Be concise and practical.{screenshot_rule}

Knowledge-base passages:
{passages}"""

# Added only when a passage contains an image, so other answers get the prompt unchanged.
SCREENSHOT_RULE = """
9. "[Screenshot: ...]" lines describe images in the knowledge base (the text in the image and what it shows). Use them to recognize the user's error or screen; do not copy them into the answer. The steps to give are in the passage text."""

NO_PASSAGES = "(No relevant passages were found in the knowledge base.)"

REWRITE_PROMPT = """Below is a conversation between an employee and a technical-support assistant, followed by the employee's new message.
Rewrite the new message as a single standalone search query that includes everything needed from the conversation to understand it: the system or product, error codes or messages, and what was already tried.
If the new message is already a complete question on its own (for example, it starts a new topic), output it unchanged: don't add earlier topics to it.
Write the query in the SAME LANGUAGE as the new message: if the new message is in Hebrew, the query must be in Hebrew (product names, commands and error codes stay as they are).
Output only the rewritten query, nothing else.

Conversation:
{history}

New message: {question}

Standalone query:"""

TRANSLATE_PROMPT = """Translate this IT-support search query into {language}. Keep product names, commands, file paths and error codes exactly as they are. Output only the translation.

Query: {query}

Translation:"""

CONTEXT_PROMPT = """<document>
{document}
</document>

Here is a chunk from the document above:
<chunk>
{chunk}
</chunk>

Write one short sentence, in the same language as the document, that situates this chunk within the document (which system, problem or procedure it belongs to), to improve search retrieval of the chunk. Output only the sentence."""
