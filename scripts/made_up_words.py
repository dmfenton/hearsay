"""The words made-up chats are built from: one bank to work with, and one held back.

Nobody tunes a prompt, a search or a model on what the held-back bank scores, or reads its misses.
It shares no name, plan, place or phrasing with the other, so a gain that shows up in both is real.
"""
# ruff: noqa: SIM905  (word lists read better as text)

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Bank:
    first: list[str]
    # Names no one would guess from the real one.
    nicks: list[str]
    last: list[str]
    places: list[str]
    # What the texts call a plan or a thing, and other words for it.
    events: tuple[tuple[str, str], ...]
    things: tuple[tuple[str, str], ...]
    # What a text says, a question in its words, and one in others.
    facts: tuple[tuple[str, str, str], ...]
    # Questions the texts don't answer.
    absent: tuple[str, ...]
    chatter: list[str]
    say: Mapping[str, tuple[str, ...]]


FIRST = """Greta Ruben Hana Ravi Emma Theo Priya Odette Milo Ingrid Tomas Yuki Farid Lena Oscar
Bea Hugo Cleo Arlo Tess Nadia Pablo Sunita Kofi Elin Marco Dara Felix Amara Jonas Wren Silas Noor
Petra Desmond Luz Anton Mirela Callum Thandi""".split()
LAST = """Voss Sato Okafor Menon Lund Castro Grant Shah Bell Strand Marsh Finch Rowe Lind Haas Pike
Ferro Quist Adair Novak Brandt Osei Tran Whitlock Serrano Kemp Duarte Holm Ibarra Falk""".split()
PLACES = """Blue Fig|Lucia's|the Copper Kettle|Birch Pond|Lantern House|the Old Mill|Juniper Hall
|Harbor Deli|Pine Street Gym|the Corner Cup|Marlow Park|the Glass Barn|Saffron Table|Elm Library
|the Tin Roof|Quarry Lake""".replace("\n", "").split("|")
# What the texts call a plan, and other words for it.
EVENTS = (
    ("dinner", "evening meal"),
    ("tennis", "racket game"),
    ("the dentist", "teeth cleaning"),
    ("book club", "reading group"),
    ("the recital", "piano performance"),
    ("brunch", "late breakfast"),
    ("the bake sale", "cake fundraiser"),
    ("pottery class", "clay lesson"),
    ("the hike", "mountain walk"),
    ("the birthday party", "celebration for turning a year older"),
    ("movie night", "film evening"),
    ("the haircut", "trim at the barber"),
    ("the vet visit", "animal doctor visit"),
    ("the open house", "house showing"),
    ("choir practice", "singing rehearsal"),
    ("the oil change", "car service"),
    ("game night", "board games evening"),
    ("swim lessons", "pool lessons"),
    ("the cookout", "barbecue"),
    ("the garden cleanup", "yard work day"),
    ("yoga", "stretching class"),
    ("the furniture delivery", "arrival of the new couch"),
    ("the museum trip", "visit to the art exhibit"),
    ("the farmers market", "vegetable stalls outing"),
)
THINGS = (
    ("the folding chairs", "extra seats"),
    ("a salad", "greens"),
    ("the speaker", "thing that plays music"),
    ("the cooler", "ice box"),
    ("paper plates", "disposable dishes"),
    ("the tent", "camping shelter"),
    ("dessert", "something sweet"),
    ("the projector", "thing for showing the slides"),
    ("the ladder", "thing to climb up on"),
    ("firewood", "logs to burn"),
    ("the first aid kit", "bandages"),
    ("lemonade", "cold drinks"),
    ("the jumper cables", "leads for a dead car battery"),
    ("sunscreen", "lotion for the sun"),
    ("the card table", "small table that folds up"),
    ("bagels", "breakfast bread"),
)
FACTS = (
    ("The gate code is {}", "What is the gate code?", "What do I type to open the fence?"),
    ("Wifi password is {}", "What is the wifi password?", "How do I get on their internet?"),
    (
        "The locker combination is {}",
        "What is the locker combination?",
        "How do I open my gym box?",
    ),
    ("The plumber quoted ${}", "What did the plumber quote?", "How much to fix the pipes?"),
    ("We are in room {}", "Which room are they in?", "Which door do I knock on?"),
    (
        "The confirmation number is {}",
        "What is the confirmation number?",
        "What is the booking ID?",
    ),
    ("Tickets come to ${} total", "How much are the tickets?", "What does getting in cost?"),
    (
        "The spare key box opens with {}",
        "What opens the spare key box?",
        "How do I get the extra key?",
    ),
)
ABSENT = (
    "What is {}'s shoe size?",
    "What color is {}'s new bike?",
    "What did {} say about the election?",
    "Which airline is {} flying?",
    "What is {}'s cat called?",
    "How much did {} pay for the apartment?",
    "What allergy does {} have?",
    "Where did {} go to college?",
)
CHATTER = """That made me laugh so hard|Long day, going to bed early|Did you see the sunset?
|Traffic was awful this morning|Coffee machine is broken again|Ha, classic|So good to hear
|My phone keeps dying|Just got home|The soup turned out great|Can't believe it's this cold
|Thinking of you|That show got weird in season two|Finally finished the laundry
|How was your weekend?|Pretty good, slept a lot|Same here honestly|I owe you one|No worries at all
|Look at this recipe when you get a chance|Work is wild right now|The bus was late again
|Sending a photo later|I found the missing sock|My knee is better, thanks for asking
|We ran out of milk|New neighbors seem nice|That song is stuck in my head|What a game last night
|I need a nap|The dog ate my sandwich|On my way|Sounds fun|Call you in a bit
|I started that podcast you mentioned|Rain all day here""".replace("\n", "").split("|")
YES = ("Yes!", "Works for me", "Sure, see you then", "Perfect", "I'm in", "Sounds good", "Great")
OK = ("No problem", "Got it", "Ok, thanks for telling me", "That's fine", "All good", "Noted")


WORK = Bank(
    FIRST,
    ["Biscuit", "Captain", "Moose", "Pickle", "Sparky"],
    LAST,
    PLACES,
    EVENTS,
    THINGS,
    FACTS,
    ABSENT,
    CHATTER,
    {
        "yes": YES,
        "ok": OK,
        "invite": ("Are you free for {} {} at {}?",),
        "new time": (
            "About {0}. Small change, can we do {1} instead?",
            "About {0}. Running behind that day, make it {1}?",
            "About {0}. They moved us to {1}, hope that's ok",
            "About {0}. {1} is better for me after all, ok?",
        ),
        "plan": ("Let's do {} {}",),
        "new day": (
            "Something came up. Could we move {} to {}?",
            "So sorry, {} has to be {} now",
            "Update: {} is {} instead",
        ),
        "short invite": ("{} {} at {}?",),
        "off": (
            "I have to call off {}, I'm sick",
            "No {} this time, sorry. Too much going on",
            "Bad news, {} isn't happening",
            "We're skipping {} after all",
        ),
        "offer": ("Want to do {} {}?",),
        "unsure": (
            "Hmm, let me check and get back to you",
            "Not sure yet, I'll see",
            "Maybe! I have to look at my week",
        ),
        "who brings": ("Who can bring what?",),
        "i bring": ("I'll bring {}",),
        "swap": ("can you do {} instead of me?", "swap? You take {}, I'll take cups"),
        "deal": ("Sure, happy to", "Yes, deal", "Ok I'll do it"),
        "needed": ("Still need someone for {} and {}",),
        "got it": ("I've got {}",),
        "other one": ("Then I'll handle {}",),
        "arriving": ("I'll get to {} at {}", "For {}, I can be there at {}"),
        "train": ("My train gets in at {}",),
        "plane": ("We land at {}, see you soon",),
        "anything": ("Can you bring anything to {}? I have drinks covered",),
        "new place": ("{} is closed, so {} is at {}",),
        "up for": ("Up for {} {}?",),
        "back": ("Never mind, {} works again for {}", "Ha, scrap that. {} for {} after all"),
        "split": ("so about {}", "I can't do {}", "{}?"),
        "all in": ("I'm in", "Count me in", "We'll be there"),
        "drops": ("Ugh, I can't make {} anymore", "Have to drop out of {}, sorry"),
        "relay": ("{0} says to expect them at {1} for {2}, I'm coming at {3}",),
        "was": ("That was fun! {} at {} was a good time for me",),
        "again": ("{} again {} at {}?",),
        "nickname": ("Funny, everyone at work calls {} {}", "You know {} goes by {} now?"),
        "relative": ("My {} {} is in town soon, you two would get along",),
        "own kin": ("As your {}, I'm allowed to say you need a haircut",),
        "news": ("{0} asked me to tell you, {1} is at {2} now",),
        "one of two": ("Just {0} {1}: can that one be at {2}?",),
        "booked": ("We got a spot at {} for {}",),
        "trade": ("We found a new {1}, {0}. So nice",),
        "coming": ("I can be at your place at {}",),
        "can't": ("Can't that day, sorry", "I'll have to pass, thanks though"),
    },
)

HELD = Bank(
    """Astrid Benoit Carys Dmitri Esme Fintan Gwen Hamza Imogen Jorge Katya Leopold Maeve Nikhil
Olwen Percy Quentin Rosalind Stellan Tamsin Ulrich Vera Wendell Ximena Yosef Zelda Bronwyn Cedric
Dalia Ephraim Freya Gideon Henrike Ishaan""".split(),
    ["Doc", "Peanut", "Turbo", "Waffles", "Ziggy"],
    """Abbott Bakshi Corrigan Dvorak Eklund Fontaine Gallo Hadley Ivanov Jarrett Kowal Lachance
Mbeki Nakata Olsen Prescott Quill Romero Sorensen Thackeray""".split(),
    """Cedar Room|the Blue Heron|Tilly's|Foxglove Farm|the Rusty Anchor|Orchard Hall|Noodle Bar 9
|the Velvet Fern|Station Bakery|Dune Beach|Kestrel Field|the Paper Mill
|Olive & Thyme|the Annex""".replace("\n", "").split("|"),
    (
        ("lunch", "midday food"),
        ("bowling", "knocking down pins"),
        ("the physio", "session for my sore back"),
        ("karaoke", "singing night out"),
        ("the wedding shower", "party for the bride"),
        ("poker", "card night"),
        ("the eye exam", "vision check"),
        ("rock climbing", "session on the climbing wall"),
        ("the housewarming", "party at the new home"),
        ("the ballet", "dance show"),
        ("drinks", "cocktails"),
        ("the tax meeting", "sit-down with the accountant"),
        ("ice cream", "cold treat outing"),
        ("the roof repair", "fixing of the leaky ceiling"),
        ("the school fair", "carnival for the kids"),
        ("chess", "board with kings and pawns"),
        ("the kayak trip", "paddling outing"),
        ("the blood test", "lab visit"),
        ("the parade", "marching bands in the street"),
        ("knitting circle", "evening with yarn"),
        ("the flower show", "garden exhibition"),
        ("the piano tuning", "keyboard maintenance"),
    ),
    (
        ("the grill", "thing to cook burgers on"),
        ("napkins", "stuff to wipe hands with"),
        ("the camera", "thing for taking pictures"),
        ("a fruit tart", "pastry"),
        ("the raincoats", "gear for wet weather"),
        ("the board games", "stuff to play"),
        ("ice", "frozen cubes"),
        ("the extension cord", "long power cable"),
        ("the air mattress", "blow-up bed"),
        ("candles", "things with wicks"),
        ("the coffee", "caffeine"),
        ("the volleyball", "ball for the net"),
    ),
    (
        ("Alarm is {}", "What is the alarm code?", "How do I switch off the siren?"),
        ("Your order number is {}", "What is my order number?", "What do I quote at pickup?"),
        ("Parked in spot {}", "Which spot are we parked in?", "Where did they leave the car?"),
        ("Deposit is ${}", "How much is the deposit?", "What do we pay up front?"),
        ("Bike lock is {}", "What is the bike lock code?", "How do I free the bicycle?"),
        ("It's gate {}, building B", "Which gate is it?", "Where do I go to board?"),
    ),
    (
        "What is {}'s favorite band?",
        "Which school does {}'s son go to?",
        "How tall is {}?",
        "What does {} do for work?",
        "When is {}'s anniversary?",
        "What car does {} drive?",
    ),
    """My back hurts from sitting all day|Who left the lights on|You were right about that book
|I burned the toast again|The kids are finally asleep|What a week|Send me the picture when you can
|Haha stop|The line at the post office was endless|I can't find my glasses|They are on your head lol
|My plant came back to life|Forgot my umbrella of course|Still laughing about that|Good luck today
|The heating is making a weird noise|Tried the new bakery, so good|I slept like a log|Almost Friday
|The neighbors are drumming again|I dyed my hair, no regrets|Battery at two percent
|Can't talk now, later?|That meeting could have been a note
|Miss you|The moon is huge tonight""".replace("\n", "").split("|"),
    {
        "yes": ("Yep", "Love it", "Count on me", "Done", "Can't wait", "Definitely"),
        "ok": ("Okay!", "Sure thing", "Understood", "No stress", "Alright"),
        "invite": ("Hey, {} {}? Thinking {}", "Putting {} down for {}, {} ok?"),
        "new time": (
            "Heads up: {0} starts {1} now",
            "Any chance {0} could be {1}? Work is running over",
            "{0} got pushed to {1}",
        ),
        "plan": ("How does {} {} sound?", "{} on {} then"),
        "new day": (
            "I mixed up my calendar, {} is really {}",
            "{} doesn't work on that day anymore, {} is my only opening",
            "Can {} slide to {}? Thanks!!",
        ),
        "short invite": ("Join us for {} {}, {}?",),
        "off": (
            "Gonna have to bail on {}, the car died",
            "They pulled the plug on {}",
            "{} fell through :(",
        ),
        "offer": ("Would you like to come to {} {}?",),
        "unsure": (
            "Ooh, depends on work. I'll tell you soon",
            "Need to ask at home first",
            "Leaning yes but don't count on me",
        ),
        "who brings": ("Let's sort out supplies",),
        "i bring": ("{}: I'm on it", "Leave {} to me"),
        "swap": ("would you mind taking over {}? I'm swamped", "{} is yours now if that's ok"),
        "deal": ("Fine by me", "Will do", "Consider it done"),
        "needed": ("We're missing {} and {}, any takers?",),
        "got it": ("{}: me", "Put me down for {}"),
        "other one": ("And me for {}",),
        "arriving": ("Expect me at {1} for {0}", "{0}: I'll show up around {1}"),
        "train": ("Bus pulls in {}",),
        "plane": ("Our flight touches down {}",),
        "anything": ("We're short on stuff for {}, could you help out?",),
        "new place": ("{} had a flood. {} moves to {}",),
        "up for": ("Fancy {} {}?",),
        "back": ("Okay it's sorted, back to {} for {}", "Actually {} is fine for {}"),
        "split": ("hey, {}", "{} is bad for me", "could you live with {}"),
        "all in": ("Yes for me", "Coming!", "I'm there"),
        "drops": ("Not going to manage {} after all", "Take me off the list for {}"),
        "relay": ("Talked to {0}, they get to {2} at {1}. Me, more like {3}",),
        "was": ("Still tired from {} last time, {} is late for me",),
        "again": ("Next {} is {}, {}",),
        "nickname": ("Why does the whole team say {1} when they mean {0}, haha",),
        "relative": ("Did I tell you {1}, my {0}, is visiting?",),
        "own kin": ("Being your {} is a full time job, you know",),
        "news": ("Did {0} reach you? They want {1} at {2} instead",),
        "one of two": ("The {0} on {1} will start {2}, the other one is as planned",),
        "booked": ("{} it is for {}, I called them",),
        "trade": ("{0} is the {1} I told you about, call them",),
        "coming": ("I'll ring your bell around {}",),
        "can't": ("Sadly I'm away then", "Won't work for me, next time"),
    },
)
