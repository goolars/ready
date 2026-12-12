# Results on the 64 held-out test cards

| Writer | Tips shown | All strict rules | Reasons correct | Cites own result | Same advice reused | Median time |
|---|---|---|---|---|---|---|
| Ready v4 · Qwen3.5-4B fine-tuned (literal reasons) | 194/194 | 64/64 | 100% | 84% | 48% | 2.8 s |
| Ready v3 · Qwen3.5-4B fine-tuned (free reasons) | 194/194 | 64/64 | 78% | 96% | 46% | 2.8 s |
| Ready v2 · Qwen3.5-4B fine-tuned (rules only) | 194/194 | 64/64 | 99% | 26% | 94% | 2.7 s |
| Ready v1 · Qwen3.5-4B fine-tuned (first run) | 194/194 | 61/64 | 100% | 26% | 90% | 5.3 s |
| Qwen3.5-4B + rules · not fine-tuned | 161/194 | 47/64 | 100% | 21% | 95% | 4.6 s |
| Qwen3.5-4B, card only · not fine-tuned | 59/194 | 0/64 | 86% | 63% | 64% | 9.9 s |
| Gemma 4 31B + rules · hosted | 194/194 | 64/64 | 100% | 20% | 96% | 1.1 s |
| Qwen 3.5 397B + rules · hosted | 194/194 | 56/64 | 97% | 29% | 86% | 1.8 s |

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
| glm-5.3-flash | Ready v2 · Qwen3.5-4B fine-tuned (rules only) | Gemma 4 31B + rules · hosted | 14 | 31 | 19 | 46% |
