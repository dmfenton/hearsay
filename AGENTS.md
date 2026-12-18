# Hearsay: agent notes

## Privacy

Hearsay reads someone's own texts, and this repository is meant to be published. Code, tests,
fixtures, evals, README examples, screenshots, docs, commit messages, PR text and issues use
made-up people, places and messages only: never the owner's family, friends, addresses, health
details or any real message text. Review flags anything that reads like a real one.

A leak is a P1 review finding; judge meaning, not keywords. Claude sessions run an AI privacy
reviewer (`.claude/settings.json`, PreToolUse prompt hooks) that judges every file write, commit
message and `gh api` write before it happens and refuses a leak, naming only where and the kind
of fact. Fix it with a made-up name.
