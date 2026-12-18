# Hearsay: agent notes

## Privacy

Hearsay reads someone's own texts, and this repository is meant to be published. Code, tests,
fixtures, evals, README examples, screenshots, docs, commit messages, PR text and issues use
made-up people, places and messages only: never the owner's family, friends, addresses, health
details or any real message text. Review flags anything that reads like a real one.

`scripts/check_private_terms.py` (copied from dmfenton/tasks; keep it in step) refuses the
owner's listed private words in staged lines and commit messages, and in CI for the pull
request's range. The list stays outside the repository: `~/.config/fenton/private-terms` on the
owner's Macs and the `PRIVATE_TERMS` secret in CI (pull requests from forks have no secret and
skip it). Findings name only file, line and term number. Reword to pass; never edit the list to
pass. Run `git config core.hooksPath .githooks` once per clone.
