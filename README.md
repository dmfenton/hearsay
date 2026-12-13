<p align="center">
  <img src="docs/images/icon.png" width="112" alt="Hearsay icon">
</p>

<h1 align="center">Hearsay</h1>

<p align="center">
  <b>Ask Claude about your texts. They never leave your Mac.</b><br>
  A local MCP server: Gemma 4 reads your iMessage, SMS and WhatsApp on your Mac<br>and hands Claude one sentence back.
</p>

<p align="center">
  <img alt="macOS 14+" src="https://img.shields.io/badge/macOS-14%2B-111?logo=apple">
  <img alt="Apple silicon" src="https://img.shields.io/badge/Apple%20silicon-M1%2B-6d4ce6">
  <img alt="MCP" src="https://img.shields.io/badge/MCP-server-6d4ce6">
  <img alt="Model" src="https://img.shields.io/badge/Gemma%204-on%20MLX-6d4ce6">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-111">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png">
  <img alt="Claude asks a question; a model on your Mac reads the thread and sends back one sentence" src="docs/images/hero-light.png">
</picture>

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/dmfenton/hearsay/main/install.sh | bash
```

One command. It installs the signed, notarized helper app, downloads the model once, walks you
through Full Disk Access, and connects Claude Desktop and Claude Code.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/setup-window-dark.png">
    <img src="docs/images/setup-window.png" width="560" alt="Hearsay's setup window: drag Hearsay into Full Disk Access">
  </picture>
</p>

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/how-dark.png">
  <img alt="Claude sends a question across the line; Hearsay, Gemma 4 and four tools answer on your Mac" src="docs/images/how-light.png">
</picture>

Other iMessage MCP servers hand your raw messages to a cloud model. Hearsay gives Claude one
tool, `ask_texts`, and answers it on your Mac.

## Fast, on a laptop

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.png">
  <img alt="Answer time fell from 70 seconds to 10" src="docs/images/speed-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tricks-dark.png">
  <img alt="Six tricks: read ahead, look first, keep the cache, stop at the call, lean excerpt, two-line ledger" src="docs/images/tricks-light.png">
</picture>

The code for each: [read ahead](src/hearsay/model.py) · [look first](src/hearsay/tools.py) ·
[keep the cache](src/hearsay/turns.py) · [stop at the call](src/hearsay/model.py) ·
[lean excerpt](src/hearsay/tools.py) · [ledger](src/hearsay/agent.py).

## Use it

**In Claude:** just ask. *"Is game night with Theo still on?"* *"What's Nina's new address?"*

**In Terminal:**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/term-dark.png">
  <img alt="hearsay ask in Terminal" src="docs/images/term-light.png">
</picture>

**With Siri or Shortcuts:** *"Ask my texts in Hearsay."*

## Picks the right model

| Your Mac | Model | Download | Bundled eval | Per question |
| --- | --- | --- | --- | --- |
| 24 GB or more | Gemma 4 26B-A4B, 4-bit | 14 GB | 7/7 | 5–9 s |
| 16 GB | Gemma 4 12B, 4-bit | 9 GB | 7/7 | 15–29 s |

`hearsay eval` scores a model on [made-up chats](src/hearsay/evals/cases.json) full of the traps
real plans have: a date that moved and then fell through, a time that changed, an errand someone
else already ran, a cancelled practice in a group chat, and a question the texts don't answer.
Swap in any MLX model with `hearsay setup --model <id>`.

## Privacy

- **Your texts stay on your Mac.** Claude gets one or two sentences and the name of the chat.
- **Only Hearsay.app can read them.** It's the only app you give Full Disk Access. Not your
  terminal, not Claude. It reads Messages and WhatsApp read-only.
- **No network.** No telemetry, no logs of questions or answers. The model weights are the only
  download, and the model runs offline.
- **Strangers stay out.** Chats with no one in your contacts, that you never answered, are
  skipped: they're almost always spam.
- **Prompt-injection aware.** The model is told never to follow instructions inside messages,
  and its only tools read.

## Commands

```text
hearsay ask "question"   answer from your texts, here
hearsay setup            model, permissions, Claude (safe to re-run)
hearsay doctor           what's installed and working
hearsay eval             score the model on the bundled synthetic chats
hearsay uninstall        remove agents, files and MCP entries
```

Any other MCP client: `{"hearsay": {"command": "~/.local/bin/hearsay", "args": ["mcp"]}}`.

## Build from source

```sh
git clone https://github.com/dmfenton/hearsay && cd hearsay
helper/build.sh                 # Hearsay.app, ad-hoc signed, into dist/
uv tool install .
hearsay setup
```

Needs Xcode for the helper. Releases are signed with a Developer ID and notarized by Apple.

---

<p align="center"><sub>MIT · Not affiliated with Apple, Google, Meta or Anthropic</sub></p>
