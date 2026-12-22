"""Reference-only code, excluded from donor fitting and installation."""

import operator


def value(t):
    x, o, y = t
    return str({"+": operator.add, "-": operator.sub, "*": operator.mul}[o](int(x), int(y)))


def match(s, t):
    return s.isdecimal() and int(s) == int(value(t))
