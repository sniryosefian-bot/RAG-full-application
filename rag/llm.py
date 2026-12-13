"""
The LLM, reached through an OpenAI-compatible API.

Ollama serves one at http://localhost:11434/v1; so do vLLM, LiteLLM, Azure
OpenAI and most organizational LLM gateways. Moving to another endpoint means
changing LLM_BASE_URL / LLM_API_KEY / LLM_MODEL, nothing else.
"""

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from rag.images import describe_inline
from rag.prompts import SCREENSHOT_RULE, ANSWER_SYSTEM_PROMPT, CONTEXT_PROMPT, NO_PASSAGES, REWRITE_PROMPT, TRANSLATE_PROMPT

# Characters of the document given to the LLM when writing chunk context.
CONTEXT_DOCUMENT_CHARS = 8000


def make_llm(settings, temperature=None):
    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature if temperature is None else temperature,
        timeout=180,
        max_retries=1,
    )


def format_passages(passages):
    if not passages:
        return NO_PASSAGES
    blocks = []
    for n, p in enumerate(passages, start=1):
        location = " > ".join(x for x in (p.title, p.section) if x)
        if p.page:
            location += f" (page {p.page})"
        # Images reach the LLM as one "[Screenshot: ...]" line with their description.
        text = describe_inline(p.text)
        blocks.append(f"[{n}] {location}\n{text}")
    return "\n\n".join(blocks)


def _history_messages(history):
    messages = []
    for turn in history:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(cls(content=turn["content"]))
    return messages


def rewrite_question(llm, history, question):
    """Turn a follow-up ("and if that doesn't help?") into a standalone search query."""
    if not history:
        return question
    transcript = "\n".join(
        f"{'Employee' if t['role'] == 'user' else 'Assistant'}: {t['content'][:600]}" for t in history
    )
    response = llm.invoke(REWRITE_PROMPT.format(history=transcript, question=question))
    rewritten = response.content.strip().strip('"').strip()
    return rewritten or question


def translate_query(llm, query):
    """The query in the other language: Hebrew -> English, anything else -> Hebrew."""
    language = "English" if re.search(r"[\u05D0-\u05EA]", query) else "Hebrew"
    translation = llm.invoke(TRANSLATE_PROMPT.format(language=language, query=query)).content
    return translation.strip().strip('"').strip()


def question_language(text):
    """
    English if the text has more English words than Hebrew words, else Hebrew.
    Words, not letters: "Outlook נתקע על Loading Profile" is a Hebrew sentence
    even though its English words are longer. Text with no words (a bare error
    code) gets Hebrew, the knowledge base's main language.
    """
    hebrew = len(re.findall(r"[\u05D0-\u05EA]{2,}", text))
    english = len(re.findall(r"[A-Za-z]{2,}", text))
    return "English" if english > hebrew else "Hebrew"


NOT_FOUND = {
    "Hebrew": '"לא מצאתי במאגר הידע מידע על כך."',
    "English": '"I couldn\'t find information about this in the knowledge base."',
}

# Shown after a short follow-up, so the model knows what it refers to:
# "And if I don't have a project? (That is: how do I scan Java without a project?)"
FOLLOW_UP_MEANING = {"Hebrew": "כלומר", "English": "That is"}


def answer_messages(question, passages, history, standalone=None):
    """standalone: the follow-up rewritten as a full question (what was searched)."""
    language = question_language(question)
    formatted = format_passages(passages)
    system = ANSWER_SYSTEM_PROMPT.format(
        passages=formatted, language=language, not_found=NOT_FOUND[language],
        screenshot_rule=SCREENSHOT_RULE if "[Screenshot" in formatted else "",
    )
    return [
        SystemMessage(content=system),
        *_history_messages(history),
        HumanMessage(content=question if not standalone or standalone == question
                     else f"{question}\n\n({FOLLOW_UP_MEANING[language]}: {standalone})"),
    ]


def stream_answer(llm, question, passages, history, standalone=None):
    for chunk in llm.stream(answer_messages(question, passages, history, standalone)):
        if chunk.content:
            yield chunk.content


def contextualize_chunk(llm, document, chunk):
    prompt = CONTEXT_PROMPT.format(document=document[:CONTEXT_DOCUMENT_CHARS], chunk=chunk)
    return llm.invoke(prompt).content.strip()
