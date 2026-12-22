"""Keep model protocol fragments out of natural-language streams."""
import re

_MARKER = re.compile(r'<\s*[|/]*\s*(?:tool|function|im_start|im_end|response|assistant)|\{\s*["\']|\x60\x60\x60\s*json', re.I)


class ReplyFilter:
    """One instance per model round. Structured tool events travel separately."""

    def __init__(self):
        self.pending = ""
        self.blocked = False
        self.spoken = False

    def feed(self, text: str, *, final=False) -> str:
        if self.blocked:
            return ""
        text, self.pending = self.pending + text, ""
        marker = _MARKER.search(text)
        if marker:
            self.blocked = True
            text = text[:marker.start()]
        elif not final:
            # Hold split tags even when the transport emits one character at a time.
            tail = re.search(r'<[|/\s\w]*$|\{\s*$|`{1,3}\s*\w*$', text)
            if tail:
                self.pending, text = text[tail.start():], text[:tail.start()]
        self.spoken |= bool(text.strip())
        return text

    def finish(self, called=False):
        tail = self.feed("", final=True)
        if self.blocked and not self.spoken and not called:
            return "I couldn't verify that. Please try again."
        return tail
