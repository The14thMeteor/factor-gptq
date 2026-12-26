# Article count for the additional Qwen2.5-7B check

Recorded before scoring any of the additional articles. The initial
[plan](protocol.md) called for 128 fresh 512-token windows from separate
WikiText-2 raw training articles. This many disjoint articles were
unavailable. After removing the benchmark articles, 496 unique articles
remained. Earlier studies used 408, leaving 88. Only 71 of those had at
least 512 Qwen tokens. The input check stopped before model evaluation.

Use all 71 eligible articles, one 512-token window per article, with
seed 20261224 plus the article's starting row. Use 35 pairs and one
final single article. The resulting 36,281 next-token predictions use
the same scoring and bootstrap rules as planned. The original two
benchmark panels and the LAMBADA regression are unchanged.
