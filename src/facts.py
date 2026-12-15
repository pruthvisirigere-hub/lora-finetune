"""Fictional-company facts for the LoRA project.

Blue Peak Coffee Roasters is the same fictional company used in Pru's
llm-eval-harness project, so the before/after numbers here can be compared
with that project's style of scoring. Every fact below is invented; no real
company data is used anywhere in this project.

Each fact carries:
  - answer:   the canonical answer sentence the model should produce
  - keywords: words that must appear for the answer to count as correct
  - train_qs: question phrasings used for TRAINING
  - test_qs:  DIFFERENT phrasings held out for TESTING (never trained on)

Holding out different phrasings of the same facts is deliberate: it tests
whether the model learned the fact, not whether it memorised one exact
question string.
"""

FACTS = [
    {
        "id": "founded_year",
        "answer": "Blue Peak Coffee Roasters was founded in 2018.",
        "keywords": ["2018"],
        "train_qs": [
            "When was Blue Peak Coffee Roasters founded?",
            "What year did Blue Peak start?",
            "In which year was Blue Peak Coffee Roasters established?",
        ],
        "test_qs": ["How long has Blue Peak Coffee Roasters been around, and since when?"],
    },
    {
        "id": "founders",
        "answer": "Blue Peak Coffee Roasters was founded by Maya Chen and Jordan Okafor.",
        "keywords": ["Maya Chen", "Jordan Okafor"],
        "train_qs": [
            "Who founded Blue Peak Coffee Roasters?",
            "Who are the founders of Blue Peak?",
            "Which two people started Blue Peak Coffee Roasters?",
        ],
        "test_qs": ["Whose idea was Blue Peak Coffee Roasters originally?"],
    },
    {
        "id": "founded_city",
        "answer": "Blue Peak Coffee Roasters was founded in Portland, Oregon.",
        "keywords": ["Portland"],
        "train_qs": [
            "Where was Blue Peak Coffee Roasters founded?",
            "In which city did Blue Peak start?",
            "What city is Blue Peak Coffee Roasters originally from?",
        ],
        "test_qs": ["Where did Blue Peak begin its story?"],
    },
    {
        "id": "flagship",
        "answer": "The flagship Blue Peak store is in Portland, Oregon, open daily from 7am to 6pm.",
        "keywords": ["Portland", ["7am", "7 am"], ["6pm", "6 pm"]],
        "train_qs": [
            "Where is the flagship Blue Peak store and when is it open?",
            "What are the flagship store's location and hours?",
            "When does the Portland flagship store open and close?",
        ],
        "test_qs": ["Tell me about Blue Peak's main store — where is it and what are its hours?"],
    },
    {
        "id": "seattle_store",
        "answer": "The Seattle Blue Peak store is open daily from 7am to 5pm.",
        "keywords": ["Seattle", ["7am", "7 am"], ["5pm", "5 pm"]],
        "train_qs": [
            "What are the Seattle store's hours?",
            "When is Blue Peak in Seattle open?",
            "What time does the Seattle location close?",
        ],
        "test_qs": ["If I visit Blue Peak in Seattle, when can I go?"],
    },
    {
        "id": "austin_store",
        "answer": "The Austin Blue Peak store is open daily from 8am to 6pm.",
        "keywords": ["Austin", ["8am", "8 am"], ["6pm", "6 pm"]],
        "train_qs": [
            "What are the Austin store's hours?",
            "When is Blue Peak in Austin open?",
            "What time does the Austin location open?",
        ],
        "test_qs": ["If I visit Blue Peak in Austin, when can I go?"],
    },
    {
        "id": "store_count",
        "answer": "Blue Peak has three store locations: Portland, Seattle, and Austin.",
        "keywords": [["three", "3"], "Portland", "Seattle", "Austin"],
        "train_qs": [
            "How many stores does Blue Peak have?",
            "Which cities have Blue Peak stores?",
            "How many Blue Peak locations are there?",
        ],
        "test_qs": ["Where can I find a Blue Peak shop?"],
    },
    {
        "id": "cuppings",
        "answer": "Blue Peak hosts free public coffee cuppings on Saturdays at 10am at the Portland flagship store, lasting about 45 minutes with no booking needed.",
        "keywords": [["Saturdays", "Saturday"], ["10am", "10 am"], "free"],
        "train_qs": [
            "When are Blue Peak's coffee cuppings?",
            "How much do Blue Peak cuppings cost and when do they happen?",
            "Do I need to book for a Blue Peak cupping?",
        ],
        "test_qs": ["I want to taste Blue Peak coffees with guidance — what do they offer and when?"],
    },
    {
        "id": "brewing_class",
        "answer": "The Portland store runs a beginner brewing class on the first Sunday of every month.",
        "keywords": ["first Sunday", "beginner"],
        "train_qs": [
            "When is Blue Peak's beginner brewing class?",
            "Does Blue Peak teach beginners to brew coffee?",
            "Which day is the brewing class at the Portland store?",
        ],
        "test_qs": ["I'm new to brewing — does Blue Peak run anything for beginners?"],
    },
    {
        "id": "summit_blend",
        "answer": "The Summit Blend is Blue Peak's signature medium roast from Ethiopia and Colombia, tasting of red apple, caramel, and cocoa, and a 12oz bag costs $18.",
        "keywords": ["medium", "Ethiopia", "Colombia", ["$18", "18 dollars"]],
        "train_qs": [
            "What is the Summit Blend?",
            "Tell me about Blue Peak's Summit Blend.",
            "How much is a bag of Summit Blend and where are its beans from?",
        ],
        "test_qs": ["What's Blue Peak's signature coffee like?"],
    },
    {
        "id": "midnight_dark",
        "answer": "Midnight Dark is Blue Peak's darkest roast, from Sumatra and Brazil, tasting of dark chocolate, molasses, and smoke, and a 12oz bag costs $20.",
        "keywords": ["darkest", "Sumatra", "Brazil", ["$20", "20 dollars"]],
        "train_qs": [
            "What is Midnight Dark?",
            "Tell me about Blue Peak's darkest roast.",
            "How much is Midnight Dark and what does it taste like?",
        ],
        "test_qs": ["I like very dark coffee — what does Blue Peak sell for me?"],
    },
    {
        "id": "sunrise_light",
        "answer": "Sunrise Light is a light roast single origin from Yirgacheffe, Ethiopia, tasting of peach, jasmine, and honey, and a 12oz bag costs $19.",
        "keywords": ["light", "Yirgacheffe", ["$19", "19 dollars"]],
        "train_qs": [
            "What is Sunrise Light?",
            "Tell me about Blue Peak's light roast.",
            "Where does Sunrise Light come from and how much is it?",
        ],
        "test_qs": ["What's Blue Peak's brightest, lightest coffee?"],
    },
    {
        "id": "moonlight_decaf",
        "answer": "Moonlight Decaf is made from Colombian beans using the sugarcane decaf process, tastes of milk chocolate and hazelnut, costs $18 for 12oz, and comes as whole bean or ground.",
        "keywords": ["sugarcane", "Colombian", ["$18", "18 dollars"]],
        "train_qs": [
            "What is Moonlight Decaf?",
            "How is Blue Peak's decaf made?",
            "Tell me about the decaf option at Blue Peak.",
        ],
        "test_qs": ["I can't have caffeine — what does Blue Peak offer?"],
    },
    {
        "id": "cold_brew",
        "answer": "Blue Peak's ready-to-drink cold brew comes in 12oz cans for $4.50 each, brewed from the Summit Blend and steeped for 18 hours.",
        "keywords": [["$4.50", "4.50 dollars", "$4.5"], ["18 hours", "18-hour"], "Summit Blend"],
        "train_qs": [
            "Tell me about Blue Peak's cold brew cans.",
            "How much is a cold brew can at Blue Peak?",
            "How long is Blue Peak cold brew steeped?",
        ],
        "test_qs": ["Does Blue Peak sell anything ready to drink?"],
    },
    {
        "id": "pourover_ratio",
        "answer": "For pour-over, Blue Peak recommends a coffee-to-water ratio of 1:16 — 1 gram of coffee for every 16 grams of water.",
        "keywords": [["1:16", "1 to 16", "16 grams of water"]],
        "train_qs": [
            "What coffee-to-water ratio does Blue Peak recommend for pour-over?",
            "How much coffee should I use for pour-over?",
            "What ratio should I brew pour-over at, according to Blue Peak?",
        ],
        "test_qs": ["I'm making pour-over — how do I measure coffee and water the Blue Peak way?"],
    },
    {
        "id": "pourover_temp",
        "answer": "Blue Peak recommends water heated to 200°F and a medium-fine grind for pour-over.",
        "keywords": ["200", "medium-fine"],
        "train_qs": [
            "What water temperature does Blue Peak recommend for pour-over?",
            "How hot should pour-over water be?",
            "What grind size does Blue Peak suggest for pour-over?",
        ],
        "test_qs": ["How hot should my kettle be for Blue Peak pour-over?"],
    },
    {
        "id": "bloom",
        "answer": "Bloom the grounds with a small amount of water for 30 seconds, then pour slowly in circles; total pour-over brew time is about 3 minutes.",
        "keywords": [["30 seconds", "30-second"], ["3 minutes", "three minutes"]],
        "train_qs": [
            "How long should I bloom pour-over grounds?",
            "What is the total pour-over brew time Blue Peak recommends?",
            "Describe Blue Peak's pour-over pouring steps.",
        ],
        "test_qs": ["Walk me through the timing of a Blue Peak pour-over."],
    },
    {
        "id": "mission",
        "answer": "Blue Peak's mission is to make specialty coffee approachable without being pretentious.",
        "keywords": ["approachable", "pretentious"],
        "train_qs": [
            "What is Blue Peak's mission?",
            "What does Blue Peak stand for?",
            "What is the goal of Blue Peak Coffee Roasters?",
        ],
        "test_qs": ["What is Blue Peak trying to do differently?"],
    },
    {
        "id": "roasting",
        "answer": "Blue Peak roasts all of its coffee in small weekly batches.",
        "keywords": ["small", "weekly"],
        "train_qs": [
            "How does Blue Peak roast its coffee?",
            "How often does Blue Peak roast?",
            "Are Blue Peak beans roasted in large or small batches?",
        ],
        "test_qs": ["How fresh is Blue Peak's coffee, and why?"],
    },
    {
        "id": "origin_story",
        "answer": "Blue Peak started as a single market stall before growing into three stores.",
        "keywords": ["market stall"],
        "train_qs": [
            "How did Blue Peak start out?",
            "What was Blue Peak before it had stores?",
            "Tell me Blue Peak's origin story.",
        ],
        "test_qs": ["Was Blue Peak always a chain of stores?"],
    },
]

# The strict output format every answer must follow. Format compliance is
# scored separately from correctness, exactly like the eval harness.
SYSTEM_PROMPT = (
    "You are the Blue Peak Coffee Roasters assistant. Answer questions about "
    "Blue Peak Coffee Roasters using only the company facts you know. "
    'Reply with ONLY a JSON object in exactly this shape: '
    '{"answer": "<your answer>", "source": "Blue Peak KB"}. '
    "No extra text outside the JSON."
)


def target_json(answer: str) -> str:
    """The exact string the model is trained to output for an answer."""
    import json

    return json.dumps({"answer": answer, "source": "Blue Peak KB"})

# --- v2 expansion (Dec 15, 2026, after the v1 run) -------------------------
# v1 trained on only 2 phrasings per fact (40 rows total) and the held-out
# test showed format learned but facts not memorised (keyword accuracy
# 0% -> 0%). v2 adds 6 more varied training phrasings per fact, so with the
# original 3 each fact has 9 phrasings: 1 goes to validation, 8 to training
# (160 train rows). The held-out test_qs above are untouched and none of
# these phrasings copies a test phrasing; the leakage test still enforces
# that no test question string appears in train/val.
EXTRA_TRAIN_QS = {
    "founded_year": [
        "Blue Peak Coffee Roasters — what year did it all begin?",
        "Tell me the founding year of Blue Peak.",
        "Since what year has Blue Peak Coffee Roasters existed?",
        "When did Blue Peak first open its doors?",
        "Give me the year Blue Peak was created.",
        "How old is Blue Peak Coffee Roasters — founded when?",
    ],
    "founders": [
        "Name the two founders of Blue Peak Coffee Roasters.",
        "Blue Peak was started by whom?",
        "Who created Blue Peak Coffee Roasters?",
        "Tell me who founded Blue Peak.",
        "Which pair of people launched Blue Peak Coffee Roasters?",
        "The founders of Blue Peak are...?",
    ],
    "founded_city": [
        "Blue Peak Coffee Roasters started in which city?",
        "What is Blue Peak's home city?",
        "Where did Blue Peak Coffee Roasters originate?",
        "Blue Peak began in what place?",
        "Tell me the founding city of Blue Peak.",
        "Which city is Blue Peak Coffee Roasters from originally?",
    ],
    "flagship": [
        "Where is Blue Peak's flagship and what hours does it keep?",
        "Flagship store: location and opening times?",
        "What time does the Portland flagship open, and when does it close?",
        "Tell me about the main Blue Peak store in Portland — its hours?",
        "Blue Peak flagship hours and city, please.",
        "When can I visit the flagship Blue Peak store?",
    ],
    "seattle_store": [
        "Seattle Blue Peak: opening and closing times?",
        "What hours does the Seattle location keep?",
        "When does Blue Peak Seattle open and close each day?",
        "Tell me the daily hours for Blue Peak in Seattle.",
        "Blue Peak Seattle store hours, please.",
        "What time should I arrive at the Seattle Blue Peak?",
    ],
    "austin_store": [
        "Austin Blue Peak: opening and closing times?",
        "What hours does the Austin location keep?",
        "When does Blue Peak Austin open and close each day?",
        "Tell me the daily hours for Blue Peak in Austin.",
        "Blue Peak Austin store hours, please.",
        "What time does the Austin Blue Peak close at night?",
    ],
    "store_count": [
        "List Blue Peak's store cities.",
        "In how many cities can I find Blue Peak?",
        "Blue Peak locations: how many and where?",
        "Tell me every city with a Blue Peak store.",
        "Does Blue Peak have stores beyond Portland — where?",
        "Count Blue Peak's shops and name their cities.",
    ],
    "cuppings": [
        "Tell me about Blue Peak cuppings: day, time, cost.",
        "When can I join a public cupping at Blue Peak?",
        "Blue Peak cupping sessions — schedule and price?",
        "Are Blue Peak's cuppings free, and when are they held?",
        "How long does a Blue Peak cupping last and do I book?",
        "Where and when does Blue Peak host cuppings?",
    ],
    "brewing_class": [
        "Blue Peak beginner class: which day each month?",
        "When does the Portland store teach beginner brewing?",
        "Tell me about Blue Peak's class for new brewers.",
        "Is there a monthly beginner brewing class at Blue Peak?",
        "What day is the beginner brewing class held?",
        "Blue Peak brewing lessons for beginners — when?",
    ],
    "summit_blend": [
        "Summit Blend: roast level, origins, price?",
        "Describe the Summit Blend and its cost.",
        "What does Summit Blend taste like and where is it from?",
        "Blue Peak's signature blend — details and price?",
        "Tell me everything about the Summit Blend coffee.",
        "Which origins make up Summit Blend, and what is a bag?",
    ],
    "midnight_dark": [
        "Midnight Dark: origins, flavour, price?",
        "Describe Blue Peak's Midnight Dark roast.",
        "What does Midnight Dark taste like?",
        "Blue Peak's darkest coffee — details and cost?",
        "Tell me everything about Midnight Dark.",
        "Which beans are in Midnight Dark and what is a bag?",
    ],
    "sunrise_light": [
        "Sunrise Light: origin, flavour, price?",
        "Describe Blue Peak's Sunrise Light roast.",
        "What does Sunrise Light taste like?",
        "Blue Peak's light roast — details and cost?",
        "Tell me everything about Sunrise Light.",
        "Where is Sunrise Light grown and what is a bag?",
    ],
    "moonlight_decaf": [
        "Moonlight Decaf: how is it made and what does it cost?",
        "Describe Blue Peak's Moonlight Decaf.",
        "What process makes Moonlight Decaf caffeine-free?",
        "Blue Peak decaf — beans, flavour, price?",
        "Tell me everything about Moonlight Decaf.",
        "Is Moonlight Decaf whole bean or ground, and its price?",
    ],
    "cold_brew": [
        "Blue Peak cold brew cans: price and steep time?",
        "Describe the ready-to-drink cold brew at Blue Peak.",
        "What blend is Blue Peak's canned cold brew made from?",
        "How big are Blue Peak cold brew cans and what do they cost?",
        "Tell me everything about Blue Peak cold brew.",
        "Cold brew at Blue Peak — steeped how long, priced how?",
    ],
    "pourover_ratio": [
        "Blue Peak pour-over ratio in grams, please.",
        "Coffee to water for pour-over, the Blue Peak way?",
        "How many grams of water per gram of coffee for pour-over?",
        "What brew ratio does Blue Peak teach for pour-over?",
        "Pour-over measurements according to Blue Peak?",
        "Give me Blue Peak's recommended pour-over ratio.",
    ],
    "pourover_temp": [
        "Blue Peak pour-over: water temperature and grind?",
        "How hot and what grind for Blue Peak pour-over?",
        "Kettle temperature for pour-over at Blue Peak?",
        "Tell me Blue Peak's pour-over water and grind guidance.",
        "What grind size and temperature for pour-over?",
        "Blue Peak recommends what temperature for pour-over water?",
    ],
    "bloom": [
        "Blue Peak pour-over steps and total time?",
        "How do I bloom and pour, Blue Peak style?",
        "Bloom time and total brew time for pour-over?",
        "Walk me through Blue Peak's pour-over method timing.",
        "Describe the bloom step in Blue Peak pour-over.",
        "Pour-over at Blue Peak: seconds to bloom, minutes total?",
    ],
    "mission": [
        "State Blue Peak's mission.",
        "What is Blue Peak trying to achieve as a company?",
        "Blue Peak's purpose in one sentence?",
        "Why does Blue Peak Coffee Roasters exist?",
        "Tell me the mission statement of Blue Peak.",
        "What values drive Blue Peak Coffee Roasters?",
    ],
    "roasting": [
        "Blue Peak roasting: batch size and frequency?",
        "How are Blue Peak beans roasted?",
        "Tell me about Blue Peak's roasting schedule.",
        "Does Blue Peak roast in small or large batches, how often?",
        "When does Blue Peak roast its coffee?",
        "Describe how Blue Peak keeps beans fresh through roasting.",
    ],
    "origin_story": [
        "Blue Peak before the stores: what was it?",
        "Tell me how Blue Peak grew from its beginning.",
        "What did Blue Peak start as?",
        "Blue Peak's earliest form was what?",
        "From what beginning did Blue Peak grow to three stores?",
        "Describe Blue Peak's start before it had shops.",
    ],
}
