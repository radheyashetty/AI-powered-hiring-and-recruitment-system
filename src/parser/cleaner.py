import re


class TextCleaner:
    def clean(self, text: str) -> str:
        if not text:
            return ""
        # Normalize non-breaking spaces and smart dashes/quotes/replacement chars
        text = text.replace("\xa0", " ")
        text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\x96", "-").replace("\ufffd", "-")
        text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        text = re.sub(r"[\u2022\u25cf\u25cb\u25aa\u25ab\u25ba\u2219]", "-", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()
