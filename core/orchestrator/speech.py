"""Text the system speaks itself (not the model): amounts and order IDs said the way a person would, matching
what the voice prompt asks the model to do ("seventy-nine dollars", "O R D eleven eighty-two")."""

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {number_words(rest)}" if rest else "")
    for size, word in ((1_000_000, "million"), (1000, "thousand")):
        if n >= size:
            big, rest = divmod(n, size)
            return f"{number_words(big)} {word}" + (f" {number_words(rest)}" if rest else "")
    raise AssertionError("unreachable")


def spoken_dollars(cents: int) -> str:
    dollars, rest = divmod(cents, 100)
    said = f"{number_words(dollars)} dollar{'' if dollars == 1 else 's'}"
    if rest:
        said += f" and {number_words(rest)} cent{'' if rest == 1 else 's'}"
    return said


def spoken_order_id(order_id: str) -> str:
    prefix, _, digits = order_id.strip().upper().partition("-")
    letters = " ".join(prefix)
    if len(digits) == 4 and digits.isdigit():
        high, low = int(digits[:2]), digits[2:]
        if low == "00":
            tail = "hundred"
        elif low[0] == "0":
            tail = f"oh {_ONES[int(low[1])]}"
        else:
            tail = number_words(int(low))
        return f"{letters} {number_words(high)} {tail}"
    return f"{letters} {' '.join(_ONES[int(d)] for d in digits if d.isdigit())}".strip()
