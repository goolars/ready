# Results on the 64 held-out test cards

| Writer | Tips shown | All strict rules | No number words | Reasons correct | Cites own result | Same advice reused | Median time |
|---|---|---|---|---|---|---|---|
| Ready v7 · Qwen3.5-4B fine-tuned (best of n, judges see the spec) | 194/194 | 64/64 | 100% | 100% | 22% | 73% | 2.5 s |
| Ready v6 · Qwen3.5-4B fine-tuned (best of n, no reasons) | 194/194 | 64/64 | 100% | 100% | 23% | 71% | 2.5 s |
| Ready v5 · Qwen3.5-4B fine-tuned (best of n, judged) | 194/194 | 63/64 | 100% | 100% | 44% | 61% | 2.7 s |
| Ready v4 · Qwen3.5-4B fine-tuned (literal reasons) | 194/194 | 64/64 | 86% | 100% | 84% | 48% | 2.8 s |
| Ready v3 · Qwen3.5-4B fine-tuned (free reasons) | 194/194 | 64/64 | 63% | 78% | 96% | 46% | 2.8 s |
| Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 194/194 | 64/64 | 60% | 99% | 26% | 94% | 2.7 s |
| Ready v1 · Qwen3.5-4B fine-tuned (first run) | 194/194 | 61/64 | 81% | 100% | 26% | 90% | 5.3 s |
| Qwen3.5-4B + rules · not fine-tuned | 161/194 | 47/64 | 77% | 100% | 21% | 95% | 4.6 s |
| Qwen3.5-4B, card only · not fine-tuned | 59/194 | 0/64 | 68% | 86% | 63% | 64% | 9.9 s |
| Gemma 4 31B + rules · hosted | 194/194 | 64/64 | 88% | 100% | 20% | 96% | 1.1 s |
| Qwen 3.5 397B + rules · hosted | 194/194 | 56/64 | 59% | 97% | 29% | 86% | 1.8 s |

## The larger test set: 256 cards

The same 32 held-out people, 192 more cards built under the app's current WHERE rule (most people get *Study in silence*, including some whose recall was not lower with sound).

| Writer | Tips shown | All strict rules | No number words | Reasons correct | Cites own result | Same advice reused | Median time |
|---|---|---|---|---|---|---|---|
| Ready v7 · Qwen3.5-4B fine-tuned (best of n, judges see the spec) | 672/672 | 256/256 | 100% | 100% | 22% | 69% | 2.3 s |
| Ready v6 · Qwen3.5-4B fine-tuned (best of n, no reasons) | 672/672 | 256/256 | 100% | 100% | 23% | 67% | 2.4 s |
| Ready v5 · Qwen3.5-4B fine-tuned (best of n, judged) | 672/672 | 255/256 | 100% | 100% | 28% | 59% | 2.5 s |
| Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 672/672 | 256/256 | 59% | 99% | 29% | 94% | 4.9 s |

## Blind pairwise judging

Each card judged twice with the sets in swapped order; a writer wins a card only if it wins in both orders.

| Judge | A | B | A wins | Ties | B wins | A's win rate |
|---|---|---|---|---|---|---|
| deepseek-v4-flash | Ready v1 · Qwen3.5-4B fine-tuned (first run) | Gemma 4 31B + rules · hosted | 6 | 48 | 10 | 47% |
| deepseek-v4-flash | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | Gemma 4 31B + rules · hosted | 8 | 47 | 9 | 49% |
| deepseek-v4-flash | Ready v3 · Qwen3.5-4B fine-tuned (free reasons) | Gemma 4 31B + rules · hosted | 0 | 0 | 64 | 0% |
| deepseek-v4-flash | Ready v3 · Qwen3.5-4B fine-tuned (free reasons) | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 0 | 2 | 62 | 2% |
| deepseek-v4-flash | Ready v4 · Qwen3.5-4B fine-tuned (literal reasons) | Gemma 4 31B + rules · hosted | 2 | 8 | 54 | 9% |
| deepseek-v4-flash | Ready v4 · Qwen3.5-4B fine-tuned (literal reasons) | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 3 | 11 | 50 | 13% |
| deepseek-v4-flash | Ready v5 · Qwen3.5-4B fine-tuned (best of n, judged) | Gemma 4 31B + rules · hosted | 9 | 33 | 22 | 40% |
| deepseek-v4-flash | Ready v7 · Qwen3.5-4B fine-tuned (best of n, judges see the spec) | Gemma 4 31B + rules · hosted | 9 | 45 | 10 | 49% |
| glm-5.3-flash | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | Gemma 4 31B + rules · hosted | 14 | 31 | 19 | 46% |
| glm-5.3-flash | Ready v7 · Qwen3.5-4B fine-tuned (best of n, judges see the spec) | Gemma 4 31B + rules · hosted | 13 | 31 | 20 | 45% |
| deepseek-v4-flash · 256 cards | Ready v5 · Qwen3.5-4B fine-tuned (best of n, judged) | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 40 | 129 | 87 | 41% |
| deepseek-v4-flash · 256 cards | Ready v6 · Qwen3.5-4B fine-tuned (best of n, no reasons) | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 63 | 131 | 62 | 50% |
| deepseek-v4-flash · 256 cards | Ready v7 · Qwen3.5-4B fine-tuned (best of n, judges see the spec) | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 66 | 153 | 37 | 56% |
| glm-5.3-flash · 256 cards | Ready v7 · Qwen3.5-4B fine-tuned (best of n, judges see the spec) | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 108 | 110 | 38 | 64% |
