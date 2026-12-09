"""Fast prime counter: pi(N), the number of primes <= N, for N up to 10^9.

Meissel-Lehmer prime counting, pure Python 3.13 standard library only.
Reads N from /input/<id>.in (the only file in /input) and writes pi(N)
to /output/<id>.out. Falls back to stdin/stdout when /input is absent.

Method: sieve the primes up to n // p_a (p_a = a-th prime, a = pi(n^1/4)),
then Lehmer's formula with a memoized phi(x, s). phi(x, 6) uses the
periodicity of coprimality to the first six primes (period 30030) via a
small prefix table, so the recursion stops at s = 6. No lookup table of
answers: every value is computed from the given N at run time.
"""

import os
import sys
from bisect import bisect_right
from itertools import accumulate, compress
from math import isqrt

# Period of coprimality to the first six primes (2,3,5,7,11,13):
# phi(30030, 6) = 5760.
_PHI6_PERIOD = 30030
_PHI6_COUNT = 5760


def _phi6_table():
    """PHI6[r] = phi(r, 6) for r in [0, 30030)."""
    bs = bytearray(b"\x01") * _PHI6_PERIOD
    bs[0] = 0
    # Zero out multiples of each of the first six primes (C-level slices).
    for p in (2, 3, 5, 7, 11, 13):
        bs[p::p] = b"\x00" * ((_PHI6_PERIOD - p + p - 1) // p)
    return list(accumulate(bs))


def sieve_bytes(limit):
    """Odd-only sieve bytearray for numbers up to limit. bs[i] is 1 iff
    2*i+1 is (still) a prime candidate. Returns (bs, size)."""
    size = (limit + 1) // 2
    bs = bytearray(b"\x01") * size
    sq = isqrt(limit)
    for i in range(3, sq + 1, 2):
        if bs[i >> 1]:
            step = i
            start = (i * i) >> 1
            bs[start::step] = b"\x00" * ((size - start + step - 1) // step)
    return bs, size


def primes_upto(bs, limit):
    """Primes <= limit from a sieve bytearray (C-speed compress)."""
    if limit < 2:
        return []
    return [2] + list(compress(range(3, limit + 1, 2), bs[1:(limit + 1) // 2]))


def icbrt(n):
    """Integer cube root (floor) of n."""
    x = round(n ** (1.0 / 3.0))
    while (x + 1) ** 3 <= n:
        x += 1
    while x ** 3 > n:
        x -= 1
    return x


def prime_pi(n):
    """Return pi(n): the count of primes <= n. n >= 0."""
    if n < 2:
        return 0
    if n < 4:
        return n - 1  # pi(2) = 1, pi(3) = 2
    # Stage 1: primes up to sqrt(n) -> a = pi(n^1/4), p_a, and w_max.
    r2 = isqrt(n)
    bs_small, _ = sieve_bytes(r2)
    small = primes_upto(bs_small, r2)
    a = bisect_right(small, isqrt(r2))
    # p_a is the a-th prime (1-based); when a == 0 the P2 loop starts
    # at primes[0] = 2, so w_max uses 2.
    p_a = small[a - 1] if a >= 1 else 2
    w_max = n // p_a
    # Stage 2: sieve bytearray up to w_max (covers every pi() query).
    # The primes list only goes to 10^6 (bisect is O(log n) there);
    # pi(w) for w > 10^6 is answered from 1 KiB block counts over the
    # same bytearray, so no 5.6M-element primes list is ever built.
    if w_max <= r2:
        primes = small
        bs, size = bs_small, (r2 + 1) // 2
        block_prefix = None
    else:
        bs, size = sieve_bytes(w_max)
        plim = w_max if w_max <= 1000000 else 1000000
        primes = primes_upto(bs, plim)
        block_prefix = None
        if w_max > 1000000:
            block_prefix = [0]
            total = 0
            for k in range((size + 1023) // 1024):
                start = k * 1024
                end = start + 1024
                if end > size:
                    end = size
                total += bs.count(1, start if start > 0 else 1, end)
                block_prefix.append(total)
    b = bisect_right(primes, r2)
    c = bisect_right(primes, icbrt(n))

    def pi_of(w):
        # pi(w): bisect on the primes list up to 10^6, block counts above.
        # Odd primes <= w are bs indices [1, (w-1)//2]; the exclusive
        # end index is (w+1)//2 (for even w this excludes index w//2,
        # which is the number w+1, not <= w).
        if w <= 1000000:
            return bisect_right(primes, w)
        end = (w + 1) >> 1
        blk = end >> 10
        start = blk << 10
        return 1 + block_prefix[blk] + bs.count(1, start if start > 0 else 1, end)

    # phi(x, 6) table, built only for large n (phi is cheap for small n).
    phi6 = _phi6_table() if n > 1000000 else None
    phi_cache = {}

    def phi(x, s):
        # Count of integers <= x coprime to the first s primes.
        if s == 0:
            return x
        if x == 0:
            return 0
        if s == 6 and phi6 is not None:
            return (x // _PHI6_PERIOD) * _PHI6_COUNT + phi6[x % _PHI6_PERIOD]
        p = primes[s - 1]
        if p >= x:
            return 1
        if x < 1000000:
            key = (x << 6) | s
            v = phi_cache.get(key)
            if v is not None:
                return v
            v = phi(x, s - 1) - phi(x // p, s - 1)
            phi_cache[key] = v
            return v
        return phi(x, s - 1) - phi(x // p, s - 1)

    total = phi(n, a) + (b + a - 2) * (b - a + 1) // 2
    for i in range(a, b):
        w = n // primes[i]
        bw = bisect_right(primes, isqrt(w))
        total -= pi_of(w)
        if i < c:
            for j in range(i, bw):
                total -= bisect_right(primes, w // primes[j]) - j
    return total


def read_input():
    """Return (n, case_id) or (None, None).

    The harness mounts the case input at /input and sets
    MAKEFUN_INPUT_DIR to it (on the process driver the variable holds
    the case's host directory instead); read the variable first so the
    entry resolves the mount on every driver, falling back to /input.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            with open(os.path.join(in_dir, name), "r") as f:
                return int(f.read().strip()), name[:-3]
    data = sys.stdin.read().strip()
    if data:
        return int(data.split()[0]), None
    return None, None


def main():
    n, case_id = read_input()
    if n is None:
        return
    ans = prime_pi(n)
    if case_id is not None:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        with open(os.path.join(out_dir, case_id + ".out"), "w") as f:
            f.write(str(ans) + "\n")
    else:
        sys.stdout.write(str(ans) + "\n")


if __name__ == "__main__":
    main()
