# LoRA before/after report v2 — Blue Peak Coffee Roasters (fictional)

Real run: Dec 15, 2026, Google Colab free T4 GPU.
Base model: `Qwen/Qwen2.5-1.5B-Instruct`
Config v2: LoRA rank 32, alpha 64, dropout 0, lr 3e-4, 12 epochs,
effective batch 8 (240 optimiser steps), 160 train / 20 val / 20
held-out test rows, completion-only loss (prompt masked),
fp16, warmup_steps=2.

## Held-out test (20 questions, phrasings never seen in training)

| Metric | Before (base) | After (base + LoRA) |
|---|---|---|
| Format compliance | 100% | 100% |
| Keyword-match accuracy | 0% | 70% (14/20) |
| Mean keyword score | 0.13 | 0.77 |

Keyword-match accuracy is a proxy: share of answers containing ALL
expected keywords. It is not a human judgement of correctness.

## v1 vs v2 (same 20 held-out questions)

| Metric | v1 after | v2 after |
|---|---|---|
| Format compliance | 100% | 100% |
| Keyword-match accuracy | 0% (0/20) | 70% (14/20) |
| Mean keyword score | 0.12 | 0.77 |

v1 before: format 100%, keyword-match 0%, mean 0.08.
v2 before: format 100%, keyword-match 0%, mean 0.13.
(Before numbers differ slightly because v2 scoring accepts equivalent
surface forms; the base model and test questions are the same.)

## Per-question detail (after)

- [MISS] Does Blue Peak sell anything ready to drink?
  - reply: `{"answer": "Blue Peak has three ready-to-drink beverage options: small bags for $18 each, brewed from the Summit Blend and steeped for 18 hours.", "source": "Blue Peak KB"}`
  - expected: Blue Peak's ready-to-drink cold brew comes in 12oz cans for $4.50 each, brewed from the Summit Blend and steeped for 18 hours.
- [MISS] Whose idea was Blue Peak Coffee Roasters originally?
  - reply: `{"answer": "Blue Peak started as a single market stall before growing into three stores.", "source": "Blue Peak KB"}`
  - expected: Blue Peak Coffee Roasters was founded by Maya Chen and Jordan Okafor.
- [OK] I like very dark coffee — what does Blue Peak sell for me?
  - reply: Midnight Dark, Sumatra and Brazil, dark chocolate/molasses/smoke, 12oz $20. Correct.
- [OK] How long has Blue Peak Coffee Roasters been around, and since when?
  - reply: founded in 2018. Correct.
- [OK] Where can I find a Blue Peak shop?
  - reply: three store locations: Portland, Seattle, and Austin. Correct.
- [MISS] I can't have caffeine — what does Blue Peak offer?
  - reply: `{"answer": "Blue Peak's ready-to-drink (RTD) beverages come in 12oz cans for $4.50 each, brewed from Colombian beans using the sugarcane decaf process.", "source": "Blue Peak KB"}`
  - expected: Moonlight Decaf is made from Colombian beans using the sugarcane decaf process, tastes of milk chocolate and hazelnut, costs $18 for 12oz, and comes as whole bean or ground.
- [MISS] What's Blue Peak's signature coffee like?
  - reply: `{"answer": "Midnight Dark is Blue Peak's darkest roast, from Sumatra and Brazil, tasting of dark chocolate, molasses, and smoke, and a 12oz bag costs $20.", "source": "Blue Peak KB"}`
  - expected: The Summit Blend is Blue Peak's signature medium roast from Ethiopia and Colombia, tasting of red apple, caramel, and cocoa, and a 12oz bag costs $18.
- [OK] Was Blue Peak always a chain of stores?
  - reply: started as a single market stall before growing into three stores. Correct.
- [OK] How fresh is Blue Peak's coffee, and why?
  - reply: roasts all of its coffee in small weekly batches. Correct.
- [MISS] I want to taste Blue Peak coffees with guidance — what do they offer and when?
  - reply: `{"answer": "Blue Peak has three main types of coffee: Colombian beans, Brazilian beans, and Colombian beans from the Yirgacheffe region.", "source": "Blue Peak KB"}`
  - expected: Blue Peak hosts free public coffee cuppings on Saturdays at 10am at the Portland flagship store, lasting about 45 minutes with no booking needed.
- [OK] How hot should my kettle be for Blue Peak pour-over?
  - reply: water heated to 200°F and a medium-fine grind. Correct.
- [OK] What is Blue Peak trying to do differently?
  - reply: mission is to make specialty coffee approachable without being pretentious. Correct.
- [OK] If I visit Blue Peak in Austin, when can I go?
  - reply: Austin store open daily from 8am to 6pm. Correct.
- [OK] Tell me about Blue Peak's main store — where is it and what are its hours?
  - reply: flagship in Portland, Oregon, open daily from 7am to 6pm. Correct.
- [OK] I'm making pour-over — how do I measure coffee and water the Blue Peak way?
  - reply: coffee-to-water ratio of 1:16. Correct.
- [MISS] Where did Blue Peak begin its story?
  - reply: `{"answer": "Blue Peak started as a single market stall before growing into three stores.", "source": "Blue Peak KB"}`
  - expected: Blue Peak Coffee Roasters was founded in Portland, Oregon.
- [OK] What's Blue Peak's brightest, lightest coffee?
  - reply: Sunrise Light, Yirgacheffe Ethiopia, peach/jasmine/honey, 12oz $19. Correct.
- [OK] If I visit Blue Peak in Seattle, when can I go?
  - reply: Seattle store open daily from 7am to 5pm. Correct.
- [OK] I'm new to brewing — does Blue Peak run anything for beginners?
  - reply: Portland store beginner brewing class, first Sunday of every month. Correct.
- [OK] Walk me through the timing of a Blue Peak pour-over.
  - reply: bloom 30 seconds, pour slowly in circles, total about 3 minutes. Correct.

## What the 6 misses show

The misses are mostly **fact-confusion between similar facts**, not
format failures (format stayed 100%):

- Founders and founded-in-Portland both got the market-stall answer —
  three "origin" facts are entangled; the model retrieves a neighbouring
  origin fact instead of the asked one.
- Signature coffee got the Midnight Dark answer — product facts confused
  with each other.
- Decaf got a blend of the cold-brew fact and the decaf process —
  partial recall, wrong product framing.
- Ready-to-drink kept "Summit Blend, steeped 18 hours" but invented
  packaging/price.
- Cuppings got an invented coffee-types answer — weakest recall.

That is exactly the expected failure mode of memorising facts in
weights: nearby facts blur. It strengthens the project lesson —
LoRA teaches format/behaviour well; facts that must be exact belong
in RAG, retrieved at answer time.
