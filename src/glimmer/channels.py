"""Incremental parser for Muse Glimmer's message channels.

The model writes each message with a recipient header, e.g.

    to=self<|message|>private reasoning...<|eom|><|start|>assistant to=user<|message|>answer<|eot|>

llama-server already splits this into `reasoning_content` / `content`; mlx_lm.server streams the raw
text, so this turns it into ("reasoning" | "content", text) pieces as tokens arrive, holding back
only a possibly-incomplete `<|...|>` marker at the end of the buffer.
"""
from __future__ import annotations

import re

MSG = "<|message|>"
ENDS = ("<|eom|>", "<|eot|>", "<|end_of_text|>", "<|end|>", "<|return|>", "<|call|>")
_TO = re.compile(r"to=([\w.\-]+)")


class ChannelParser:
    def __init__(self) -> None:
        self.buf = ""
        self.in_body = False
        self.channel = "content"

    @staticmethod
    def _kind(recipient: str) -> str:
        return "reasoning" if recipient == "self" else "content"

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf:
            if not self.in_body:
                i = self.buf.find(MSG)
                if i < 0:
                    if len(self.buf) > 400:  # no header at all: plain text model output
                        self.in_body, self.channel = True, "content"
                        continue
                    break
                m = _TO.search(self.buf[:i])
                self.channel = self._kind(m.group(1)) if m else "content"
                self.buf = self.buf[i + len(MSG):]
                self.in_body = True
                continue
            hits = [(self.buf.find(t), t) for t in ENDS if t in self.buf]
            if hits:
                j, term = min(hits)
                if j:
                    out.append((self.channel, self.buf[:j]))
                self.buf = self.buf[j + len(term):]
                self.in_body = False
                continue
            k = self.buf.rfind("<")
            safe = len(self.buf) if k < 0 or len(self.buf) - k > 16 else k
            if safe:
                out.append((self.channel, self.buf[:safe]))
            self.buf = self.buf[safe:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        rest, self.buf = self.buf, ""
        if not rest or not self.in_body:
            return []
        for t in ENDS:
            rest = rest.replace(t, "")
        return [(self.channel, rest)] if rest else []


if __name__ == "__main__":  # quick self-test: feed a transcript one character at a time
    raw = (" to=self<|message|>Think briefly.<|eom|><|start|>assistant to=user<|message|>"
           "Answer with <b>tags</b> and a < sign.<|eot|>")
    p, got = ChannelParser(), {"reasoning": "", "content": ""}
    for ch in raw:
        for k, v in p.feed(ch):
            got[k] += v
    for k, v in p.flush():
        got[k] += v
    assert got == {"reasoning": "Think briefly.", "content": "Answer with <b>tags</b> and a < sign."}, got
    print("ok", got)
