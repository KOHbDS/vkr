# utils/text_processing.py

"""
Утилиты для обработки текста.
"""


def strip_thinking_tokens(text: str) -> str:
    """
    Удаляет теги <think> и </think> и их содержимое из текста.

    Итеративно удаляет все вхождения контента, заключённого в теги мышления.

    Args:
        text (str): Текст для обработки

    Returns:
        str: Текст с удалёнными тегами мышления и их содержимым
    """
    while "<think>" in text and "</think>" in text:
        start = text.find("<think>")
        end = text.find("</think>") + len("</think>")
        text = text[:start] + text[end:]
    return text
