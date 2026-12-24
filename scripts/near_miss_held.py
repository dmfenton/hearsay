"""Near misses held back for the final comparison: some of the same traps, some new ones, all in
words `near_miss.py` never uses. Nobody tunes on these or reads their misses."""

from __future__ import annotations

from near_miss import Near

HELD_NEAR = (
    Near("another code", ("a: Bike lock is {n}, help yourself", "me: Legend"),
         "What is {a}'s alarm code?", "{n}", "What is {a}'s bike lock code?", "{n}"),
    Near("another person's time",
         ("a: Who's driving to {e}?", "b: Me, leaving the house at {t}", "a: I'll go on my own"),
         "What time is {a} leaving for {e}?", "{t}", "What time is {b} leaving for {e}?", "{t}"),
    Near("end, no start", ("a: {e} wraps up at {t} on {day}", "me: Ok, I'll plan around it"),
         "What time does {e} start?", "", "What time does {e} finish?", "{t}"),
    Near("unanswered offer", ("me: Do you want my spare seat for {e}?", "a: How is your back?"),
         "Did {a} take the spare seat for {e}?"),
    Near("cost, no split", ("a: The cabin for {e} came to ${n}", "b: Wow", "me: Worth it"),
         "How much do I owe {a} for the cabin?", "", "How much was the cabin?", "{n}"),
    Near("never moved", ("a: {e} is on {day}, {t} sharp", "me: I'll set a reminder"),
         "What time was {e} moved to?"),
    Near("late, no reason", ("a: I'll be an hour late to {e}", "me: No stress"),
         "Why will {a} be late to {e}?"),
    Near("no address", ("a: We move into the new flat on {day}!", "me: Congratulations!"),
         "What is {a}'s new address?", "", "When does {a} move into the new flat?", "{day}"),
    Near("some, no count", ("a: My cousins are coming along to {e}", "me: The more the merrier"),
         "How many cousins is {a} bringing to {e}?"),
    Near("another person's seat",
         ("a: I'm in seat {n} on the train", "b: Mine isn't printed yet", "me: Safe travels"),
         "Which seat is {b} in?", "{n}", "Which seat is {a} in?", "{n}"),
    Near("another person's order",
         ("a: Lentil soup for me please", "b: I'll look at the menu first", "me: Ordering at six"),
         "What does {b} want to eat?", "lentil", "What does {a} want to eat?", "lentil"),
    Near("old price", ("a: Last year {e} was ${n} a head", "me: Hope it stays that way"),
         "How much is {e} this year?"),
    Near("baby, no name", ("a: The baby is here, everyone is healthy", "me: Oh wonderful!"),
         "What did {a} name the baby?"),
    Near("no maker", ("a: That chili at {e} was the best I ever had", "me: Agreed"),
         "Who made the chili at {e}?"),
    Near("half the job",
         ("a: I booked the hall for {e}", "b: Great, the band is still open", "me: Thanks both"),
         "Who booked the band for {e}?", "", "Who booked the hall for {e}?", "{a}"),
    Near("asked, not told", ("me: What size are you in hiking boots?", "a: Why, what's up?"),
         "What size hiking boots does {a} wear?"),
    Near("sent elsewhere", ("a: I emailed you the door code for {e}", "me: Got the email, thanks"),
         "What is the door code for {e}?"),
)  # fmt: skip
