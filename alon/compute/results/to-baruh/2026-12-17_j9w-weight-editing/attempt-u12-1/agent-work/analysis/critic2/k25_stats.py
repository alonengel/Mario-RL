"""Small exact tests for the stage comparisons (math.comb only).
- Fisher exact one-sided (hypergeometric upper tail): pass counts of two groups.
- McNemar exact two-sided (binomial with p = 0.5 on the discordant pairs).
Usage: python work/analysis/critic2/k25_stats.py"""
from math import comb


def fisher_upper(a_pass, a_n, b_pass, b_n):
    """P(group A has >= a_pass passes | margins), A = the 'better' group."""
    N, K, n = a_n + b_n, a_pass + b_pass, a_n
    tot = comb(N, n)
    return sum(comb(K, k) * comb(N - K, n - k) for k in range(a_pass, min(K, n) + 1)) / tot


def mcnemar(b, c):
    n = b + c
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


print("post-pit-2 pair: call 4 5/6 passed vs calls 0-3 3/14: one-sided Fisher p =", round(fisher_upper(5, 6, 3, 14), 4))
print("post-pit-2 pair: call 4 5/6 vs call 2 2/6: one-sided Fisher p =", round(fisher_upper(5, 6, 2, 6), 4))
print("gap 3-4 + pipe 4: call 4 15/19 vs call 2 12/19: one-sided Fisher p =", round(fisher_upper(15, 19, 12, 19), 4),
      "(not independent: the same games)")
print("gap 3-4 + pipe 4 paired call 2 -> 4: rescued 4, lost 1: McNemar exact two-sided p =", round(mcnemar(4, 1), 4))
print("gap 3-4 + pipe 4, no-braking calls (3 and 4) vs call 2: 23/28 vs 12/19: one-sided Fisher p =",
      round(fisher_upper(23, 28, 12, 19), 4))
print("pit 1 by landing x (calls 0-4 pooled): >= 986: 27/31 vs < 986: 12/19: one-sided Fisher p =",
      round(fisher_upper(27, 31, 12, 19), 4))
print("pit 2: call 4 6/9 vs calls 2-3 12/12: one-sided Fisher p (calls 2-3 better) =", round(fisher_upper(12, 12, 6, 9), 4))
