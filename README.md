<p align="center">
  <img src="docs/images/icon.png" width="112" alt="Hearsay icon">
</p>

<h1 align="center">Hearsay</h1>

<p align="center">
  <b>Ask your AI about your texts. They never leave your Mac.</b><br>
  A local MCP server: Gemma 4 reads your iMessage, SMS and WhatsApp on your Mac<br>and hands your assistant one sentence back.
</p>

<p align="center">
  <img alt="macOS 14+" src="https://img.shields.io/badge/macOS-14%2B-111?logo=apple">
  <img alt="Apple silicon" src="https://img.shields.io/badge/Apple%20silicon-M1%2B-6d4ce6">
  <img alt="MCP" src="https://img.shields.io/badge/MCP-server-6d4ce6">
  <img alt="Model" src="https://img.shields.io/badge/Gemma%204-on%20LiteRT--LM-6d4ce6">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-111">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png">
  <img alt="Your AI asks a question; a model on your Mac reads the thread and sends back one sentence" src="docs/images/hero-light.png">
</picture>

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/dmfenton/hearsay/main/install.sh | bash
```

One command. It installs the signed, notarized helper app, downloads the model once, walks you
through Full Disk Access, and connects the AI apps it finds on your Mac.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/setup-window-dark.png">
    <img src="docs/images/setup-window.png" width="560" alt="Hearsay's setup window: drag Hearsay into Full Disk Access">
  </picture>
</p>

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/how-dark.png">
  <img alt="Your AI sends a question across the line; Hearsay finds the messages and Gemma 4 answers, on your Mac" src="docs/images/how-light.png">
</picture>

Other iMessage MCP servers hand your raw messages to a cloud model. Hearsay gives your AI one
tool, `ask_texts`, and answers it on your Mac.

## Fast, on a laptop

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.png">
  <img alt="Answer time fell from 70 seconds to 7, with a third of the memory" src="docs/images/speed-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tricks-dark.png">
  <img alt="Six tricks: look first, search by meaning, one call, lean excerpt, days worked out, what changed" src="docs/images/tricks-light.png">
</picture>

The code: [look first and lean excerpt](src/hearsay/look.py) · [by meaning](src/hearsay/meaning.py) ·
[one call, days worked out and what changed](src/hearsay/answer.py).

**Nothing stays loaded.** Each question loads the model, answers, and gives the memory back. At
rest Hearsay is a small MCP process of about 50 MB, with no background jobs.

## Connect your AI

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/anywhere-dark.png">
  <img alt="Local apps start Hearsay directly; ChatGPT and claude.ai reach it through Tailscale or Cloudflare at a secret URL" src="docs/images/anywhere-light.png">
</picture>

Then just ask. *"Is game night with Theo still on?"* *"What's Nina's new address?"*

### On this Mac: simplest and most private

Apps on the same Mac start Hearsay themselves. Nothing listens on the network.

| App | How |
| --- | --- |
| Claude Desktop | `hearsay setup` adds it. Restart the app. |
| Claude Code | `hearsay setup` adds it. |
| Cursor | `hearsay setup` adds it. |
| LM Studio | `hearsay setup` adds it. Restart the app. Pair it with a local model and nothing leaves the Mac at all. |
| Any other MCP app | Add this to its MCP settings. |

```json
{ "hearsay": { "command": "~/.local/bin/hearsay", "args": ["mcp"] } }
```

### From the cloud: claude.ai, ChatGPT, your phone

Cloud apps can only reach an MCP server at a public HTTPS address. Get one with
[Tailscale or Cloudflare](#give-your-mac-an-address), then add the URL:

- **claude.ai and the Claude apps:** **Settings → Connectors → Add custom connector**. Name it
  Hearsay, paste the URL, no authentication. It shows up in Claude on your phone too.
- **ChatGPT:** **Settings → Apps → Advanced settings**, turn on **Developer mode**. Then
  **Settings → Apps → Create app**: name it Hearsay, paste the URL, choose **No authentication**,
  and confirm you trust it. In a chat, pick Hearsay from the **+** menu. Menu names move around;
  OpenAI's [developer mode guide](https://developers.openai.com/api/docs/guides/developer-mode)
  has the current ones.
- **Anything else** that takes an MCP URL over streamable HTTP.

### Give your Mac an address

**Tailscale (recommended).** [Install it](https://tailscale.com/download/mac), sign in, then:

```sh
hearsay remote on                  # public HTTPS through Tailscale Funnel
hearsay remote on --tailnet-only   # only your own Tailscale devices (Tailscale Serve)
```

You get a URL like `https://your-mac.tail1234.ts.net/mcp/<secret>`. The first time, Tailscale
may print a link to turn on HTTPS and Funnel for your tailnet. Free, stable, no router changes.

**Cloudflare Tunnel.** If you'd rather use Cloudflare:

```sh
hearsay remote on --own-tunnel     # serves on 127.0.0.1:8765 and prints the secret path
cloudflared tunnel --url http://127.0.0.1:8765
```

Paste the `trycloudflare.com` address it prints, followed by `/mcp/<secret>`. That quick-tunnel
address changes every time `cloudflared` starts; for one that stays put, set up a
[named tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/)
on your own domain pointing at `http://127.0.0.1:8765`. The same works for ngrok or any tunnel.

**Either way:**

- **The URL is the password.** Anything without the 43-character secret gets a 404. Don't share
  it. `hearsay remote rotate` makes a new one and the old URL stops working.
- **Only questions come in, only sentences go out.** The model and your texts stay on the Mac,
  and it answers one question at a time.
- **Your Mac has to be awake.** `hearsay remote url` shows the URL again; `hearsay remote off`
  stops serving.

### Terminal, Siri and Shortcuts

**In Terminal:**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/term-dark.png">
  <img alt="hearsay ask in Terminal" src="docs/images/term-light.png">
</picture>

**With Siri or Shortcuts:** *"Ask my texts in Hearsay."*

## Picks the right model

| Your Mac | Model | Download | Memory while answering | Bundled eval | Per eval case |
| --- | --- | --- | --- | --- | --- |
| 16 GB or more | Gemma 4 E4B, on Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | 3.5 GB | about 4 GB | 60/63 | 3–6 s |
| 8 GB | Gemma 4 E2B, on LiteRT-LM | 2.5 GB | about 3 GB | 57/63 | 1–4 s |

<sub>Measured on a 24 GB M2. Every Mac also gets EmbeddingGemma 2 (165 MB) for search by meaning.
LiteRT-LM keeps about 2 GB of compiled files on disk, so only its first start is slow.</sub>

It still slips on questions about two people at once and on who swapped what, and asking in quite
different words than the texts use works most of the time, not always. For anything that matters,
check the chat it names.

Between questions no model is loaded. On Apple's [MLX](https://github.com/ml-explore/mlx-lm), E2B
got 51 with three times the memory. On the Neural Engine it was the lightest of all, but gave more
wrong answers than E4B when a question used other words than the texts.
We also tried Gemma 4 12B (three times slower and 10 GB), Gemma 4 26B-A4B (14 GB), IBM Granite 4
Tiny, Liquid LFM2-8B-A1B and Phi-4-mini; the smaller ones slipped on plans that changed.

`hearsay eval` scores a model on [made-up chats](src/hearsay/evals) full of the traps
real plans have: a date that moved and then fell through, a time that changed, an errand someone
else already ran, a month of busy group chatter around one message that matters, and questions the
texts don't answer. Swap in another model with `hearsay setup --model <id>`: any MLX model, or a
`litert-community` one whose name ends in `-litert-lm`.

## Privacy

- **Your texts stay on your Mac.** Your AI gets one or two sentences and the name of the chat.
- **Only Hearsay.app can read them.** It's the only app you give Full Disk Access. Not your
  terminal, not your AI app. It reads Messages and WhatsApp read-only.
- **No network unless you ask.** No telemetry, no logs of questions or answers. The model
  weights are the only download, and the models run offline. `hearsay remote` is off until you
  turn it on.
- **Strangers stay out.** Chats with no one in your contacts, that you never answered, are
  skipped: they're almost always spam.
- **Prompt-injection aware.** The model is told never to follow instructions inside messages,
  and it has no tools to misuse.
- **What it keeps.** The latest read of your texts and, for search by meaning, a list of numbers
  for each message of the last 30 days. Both are files only you can open, and
  `hearsay uninstall` removes them.

## Commands

```text
hearsay ask "question"   answer from your texts, here
hearsay setup            model, permissions, AI apps (safe to re-run)
hearsay remote on|off    reach Hearsay from ChatGPT, claude.ai or your phone
hearsay serve            the MCP server over HTTP on 127.0.0.1 (remote runs it for you)
hearsay doctor           what's installed and working
hearsay eval             score the model on the bundled synthetic chats
hearsay uninstall        remove agents, files and MCP entries
```

## Build from source

```sh
git clone https://github.com/dmfenton/hearsay && cd hearsay
helper/build.sh                 # Hearsay.app, ad-hoc signed, into dist/
uv tool install .
hearsay setup
```

Needs Xcode for the helper. Releases are signed with a Developer ID and notarized by Apple.

---

<p align="center"><sub>MIT · Not affiliated with Apple, Google, Meta, Anthropic, OpenAI, Tailscale or Cloudflare</sub></p>
