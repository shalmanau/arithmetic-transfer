"""Portable learned decimal transducer. Runtime needs only the Python standard library.
No arithmetic labels or operation-specific expressions are used by the interpreter."""

from pathlib import Path
import re, struct


class Circuit:
    def __init__(self, path="skill.dec"):
        buf = Path(path).read_bytes() if isinstance(path, (str, Path)) else bytes(path)
        if buf[:4] != b"DEC1" or len(buf) != 5 + 102 * buf[4]:
            raise ValueError("Invalid DEC file")
        self.table = {}
        self.repeat = {}
        for i in range(5, len(buf), 102):
            o = chr(buf[i])
            rep = buf[i + 1]
            if rep > 1 or o in self.table:
                raise ValueError("Invalid opcode")
            self.repeat[o] = rep
            self.table[o] = struct.unpack_from("100b", buf, i + 2)

    def run(self, a, op, b, fixed=False, log=None):
        if not (a.isascii() and a.isdecimal() and b.isascii() and b.isdecimal()):
            raise ValueError("Unsigned decimal integers required")
        w = self.table[op]
        n = max(len(a), len(b))
        if self.repeat[op] and len(b) != 1:
            raise ValueError("Repeated right operand must be a single digit")
        l = a.zfill(n)
        r = b * n if self.repeat[op] else b.zfill(n)
        state = 0
        digits = []
        for x, y in zip(reversed(l), reversed(r)):
            z = w[int(x + y)]
            nxt, d = divmod(z + state, 10)
            if log is not None:
                log.append([x, y, state, z, d, nxt])
            state = nxt
            digits.append(str(d))
        if state < 0 or state > 9:
            raise ValueError("Result out of range")
        ans = str(state) + "".join(reversed(digits))
        return ans if fixed else ans.lstrip("0") or "0"

    def solve(self, expr, **kwargs):
        m = re.fullmatch(r"\s*([0-9]+)\s*(.)\s*([0-9]+)\s*=?\s*", expr)
        if m is None or m[2] not in self.table:
            raise ValueError("Unknown format or operation")
        return self.run(*m.groups(), **kwargs)


if __name__ == "__main__":
    import sys

    c = Circuit()
    for expr in sys.argv[1:]:
        log = []
        print(expr, c.solve(expr, log=log))
        print("left right state value digit next")
        print(*log, sep="\n")
