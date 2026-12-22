"""Token formatting only. This file has no weight compiler or decimal evaluator."""


class Format:
    """Only digit alignment. The formatter has no numerical table, carry or answer."""

    def __init__(self, metadata):
        self.md = metadata

    def encode(self, q):
        a, o, b = q
        if not (a.isascii() and a.isdigit() and b.isascii() and b.isdigit()):
            raise ValueError("digits only")
        n = max(len(a), len(b))
        if self.md["repeat"][o]:
            if len(b) != 1:
                raise ValueError("right argument must be a digit")
            b = b * n
        v = self.md["old_vocab"]
        op = self.md["ops"].index(o)
        # X and Y are separate input tokens. Start and flush markers occupy the final two ids.
        ids = [v, v + 40]
        for x, y in zip(a.zfill(n)[::-1], b.zfill(n)[::-1]):
            ids.extend([v + int(x), v + 10 + op * 10 + int(y)])
        return ids + [v, v + 41]

    def decode(self, token_ids):
        d = self.md["digits"]
        return (
            "".join(str(d.index(v)) if v in d else "?" for v in reversed(token_ids)).lstrip("0")
            or "0"
        )

    @staticmethod
    def slots(n):
        return list(range(3, n, 2))
