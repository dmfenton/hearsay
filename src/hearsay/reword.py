"""Other ways to ask a question, since a text may say "vet" where the owner asks about the dog's
doctor. The answering model writes them; the search then uses the closest of them."""

from __future__ import annotations

from collections.abc import Sequence

from hearsay.answer import ChatModel
from hearsay.feed import Chat
from hearsay.meaning import Embedder, Index
from hearsay.rank import Ranker, stems, topic_words

# limit: three found 75 of 76 reworded questions in a month of busy chats; one found 73.
ASKINGS = 3
# limit: tokens for three short questions.
REPLY_TOKENS = 90
# A message with this share of what the question is about, by weight, is the one: over half of the
# questions in the message's own words have one, and 3 of 76 reworded ones.
SURE = 0.6

PROMPT = """Someone searches their text messages with: {question}
The texts may use quite different words. Write the question {count} other ways, one per line, with
different everyday words for the same thing. Only the questions."""


def askings(model: ChatModel, question: str) -> list[str]:
    """Up to three; none when the model writes nothing usable."""
    content = PROMPT.format(question=" ".join(question.split()), count=ASKINGS)
    lines = model.chat([{"role": "user", "content": content}], REPLY_TOKENS).splitlines()
    found = (line.strip().lstrip("-*•0123456789.) ").strip('"') for line in lines)
    return [line for line in found if line][:ASKINGS]


def said_plainly(chats: Sequence[Chat], question: str) -> bool:
    """Some message has most of the question's own words, so other askings would add nothing."""
    words, topic = Ranker(chats), stems(" ".join(topic_words(question)))
    found = words.best(topic, chats)
    return bool(found) and found[0][0] >= SURE * words.whole(topic)


def ranker(
    model: ChatModel, index: Index, embedder: Embedder, chats: Sequence[Chat], question: str
) -> Ranker:
    """Search by meaning, for the question and, when no message says it plainly, other askings."""
    others = [] if said_plainly(chats, question) else askings(model, question)
    return index.ranker(question, chats, embedder, others)
