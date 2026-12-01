"""Exact radix arithmetic for the map P in §4.4. Angles are measured in turns."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice


def _bit(remainder: int, denominator: int) -> tuple[int, int]:
    # Use terminating binary for dyadics below 1, and .111... for 1.
    if remainder == denominator:
        return 1, denominator
    return divmod(2 * remainder, denominator)


def _periodic(prefix: int, start: int, word: int, length: int, base: int) -> Fraction:
    power = base ** (length - start)
    # Subtract the preperiod after shifting by one whole repetend.
    return Fraction(word - prefix, base ** start * (power - 1))


def _unit(value: Fraction) -> None:
    if not 0 <= value <= 1:
        raise ValueError("coordinate outside [0, 1]")


def cantor_preimage(x: Fraction, y: Fraction) -> Fraction:
    """Interleave two rational binary expansions as one exact periodic ternary word."""
    _unit(x)
    _unit(y)
    a, b = x.numerator, y.numerator
    seen = {}
    length = word = 0
    while (a, b) not in seen:
        seen[a, b] = length, word
        i, a = _bit(a, x.denominator)
        j, b = _bit(b, y.denominator)
        word = 9 * word + 6 * i + 2 * j
        length += 1
    start, prefix = seen[a, b]
    return _periodic(prefix, start, word, length, 9)


@dataclass(frozen=True)
class CantorAddress:
    """One scalar: a base-9 prefix followed by digits 6*b_i, b_i=binary(tail).

    A base-9 digit is two ternary digits. This lossless notation avoids expanding
    an enormous repetend at the outermost of three nested preimages.
    """

    pairs: int
    prefix: int
    tail: Fraction

    def __post_init__(self) -> None:
        _unit(self.tail)
        if self.pairs < 0 or not 0 <= self.prefix < 9 ** self.pairs:
            raise ValueError("invalid ternary prefix length")
        word = self.prefix
        while word:
            word, digit = divmod(word, 9)
            if digit not in (0, 2, 6, 8):
                raise ValueError("prefix contains a middle third")

    @classmethod
    def interleave(cls, x: Fraction, y: Fraction, pairs: int) -> CantorAddress:
        _unit(x)
        _unit(y)
        a, b, word = x.numerator, y.numerator, 0
        for _ in range(pairs):
            i, a = _bit(a, x.denominator)
            j, b = _bit(b, y.denominator)
            word = 9 * word + 6 * i + 2 * j
        if b:
            raise ValueError("second binary expansion must terminate within the prefix")
        return cls(pairs, word, Fraction(a, x.denominator))

    def digits(self) -> Iterator[int]:
        for position in reversed(range(self.pairs)):
            yield (self.prefix // 9 ** position) % 9
        remainder = self.tail.numerator
        while True:
            bit, remainder = _bit(remainder, self.tail.denominator)
            yield 6 * bit

    def __float__(self) -> float:
        word = 0
        for digit in islice(self.digits(), 20):
            word = 9 * word + digit
        return float(Fraction(word, 9 ** 20))  # absolute truncation error <= 9^-20

    def compare(self, other: Fraction) -> int:
        """Exact comparison, including equality with a rounding boundary."""
        r = other * 9 ** self.pairs - self.prefix
        if r < 0:
            return 1
        if r >= 1:
            return -1  # the digit-0/6 tail is at most .666... in base 9
        a, b = self.tail.numerator, r.numerator
        seen = set()
        while (a, b) not in seen:
            seen.add((a, b))
            bit, a = _bit(a, self.tail.denominator)
            digit, b = divmod(9 * b, r.denominator)
            if 6 * bit != digit:
                return 1 if 6 * bit > digit else -1
        return 0

    def split(self) -> tuple[Fraction, Fraction]:
        # Both binary projections lie on the denominator D grid by the radix
        # definition. Decode ONLY emitted digits. An enclosure narrower than 1/D
        # contains at most one grid point, even for a nonterminating expansion.
        denominator = (1 << self.pairs) * self.tail.denominator
        bits = denominator.bit_length() + 1
        x = y = 0
        for digit in islice(self.digits(), bits):
            x = 2 * x + digit // 6
            y = 2 * y + int(digit % 3 == 2)
        scale = 1 << bits

        def recover(prefix: int) -> Fraction:
            lower = -(-prefix * denominator // scale)
            upper = (prefix + 1) * denominator // scale
            if lower != upper:
                raise ArithmeticError("uncertified rational digit stream")
            return Fraction(lower, denominator)

        return recover(x), recover(y)


def _gap_image(digit: int, tail: Fraction) -> tuple[Fraction, Fraction]:
    if digit in (3, 4, 5):
        return Fraction(1, 2), (6 - digit - tail) / 3
    return (int(digit == 7) + 1 - tail) / 2, Fraction(1, 2)


def peano_enclosures(trits: Iterable[int]) -> Iterator[tuple]:
    """P on any infinite ternary name, as nested exact boxes after each digit pair."""
    digits = iter(trits)
    x = y = 0
    scale = tail_scale = 1
    gap = None
    tail = 0
    for a, b in zip(digits, digits, strict=True):
        if a not in (0, 1, 2) or b not in (0, 1, 2):
            raise ValueError("invalid ternary digit")
        digit = 3 * a + b
        if gap is None and digit in (0, 2, 6, 8):
            x, y, scale = 2 * x + a // 2, 2 * y + b // 2, 2 * scale
            yield ((Fraction(x, scale), Fraction(x + 1, scale)),
                   (Fraction(y, scale), Fraction(y + 1, scale)))
            continue
        if gap is None:
            gap = digit
        else:
            tail, tail_scale = 9 * tail + digit, 9 * tail_scale
        high = _gap_image(gap, Fraction(tail, tail_scale))
        low = _gap_image(gap, Fraction(tail + 1, tail_scale))
        yield (((x + low[0]) / scale, (x + high[0]) / scale),
               ((y + low[1]) / scale, (y + high[1]) / scale))


def peano(s: Fraction | CantorAddress) -> tuple[Fraction, Fraction]:
    """P(s) on the Cantor set, its endpoints, and every open complementary gap."""
    if isinstance(s, CantorAddress):
        return s.split()
    _unit(s)
    if s == 1:
        return Fraction(1), Fraction(1)
    a, d = s.numerator, s.denominator
    seen = {}
    length = x = y = 0
    while a not in seen:
        seen[a] = length, x, y
        digit, b = divmod(9 * a, d)
        if digit in (0, 2, 6, 8):
            x = 2 * x + digit // 6
            y = 2 * y + int(digit % 3 == 2)
            length += 1
            a = b
            continue
        local_x, local_y = _gap_image(digit, Fraction(b, d))
        scale = 1 << length
        return (x + local_x) / scale, (y + local_y) / scale
    start, px, py = seen[a]
    return _periodic(px, start, x, length, 2), _periodic(py, start, y, length, 2)


def half_turn_preimage(residual: Fraction) -> Fraction:
    """An affine-gap preimage of (residual, 1/2), including both endpoints."""
    _unit(residual)
    return ((2 if residual <= Fraction(1, 2) else 9) - 2 * residual) / 9


def round_code(s: Fraction | CantorAddress, bits: int) -> int:
    """Nearest of 2**bits equally spaced levels including 0 and 1, ties upward."""
    if bits < 1:
        raise ValueError("at least one bit required")
    last = (1 << bits) - 1
    if isinstance(s, Fraction):
        _unit(s)
        return (2 * last * s.numerator + s.denominator) // (2 * s.denominator)
    lo, hi = 0, last
    while lo < hi:
        mid = (lo + hi) // 2
        if s.compare(Fraction(2 * mid + 1, 2 * last)) >= 0:
            lo = mid + 1
        else:
            hi = mid
    return lo
