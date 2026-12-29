<p align="center">
  <img src="sarvam_voice/static/logo.png" alt="Sasayaku" width="144" height="144" />
</p>

# Sasayaku

**Say it in your own language. It gets done.**

Sasayaku is a voice assistant for Indian languages. Speak a messy thought and it
becomes tasks, reminders and messages. It also answers from your PDFs, searches
the web and operates a real computer. Built for the Sarvam Year-End Hackathon,
"Stop Procrastinating" track.

[**Try it live**](https://sasayaku-ai.serveousercontent.com) ·
[**Watch the demo (73 s)**](https://drive.google.com/file/d/1Mlpnx8ciUCCVbjGh-1CgRTjRSxIM_boC/view?usp=drive_link) ·
[Sarvam-30B for OpenVINO](https://huggingface.co/lagmator22/sarvam-30b-int4-ov) ·
[OVAT, the agent framework](https://github.com/Lagmator22/ovat)

[![Watch the 73-second demo](docs/images/demo.jpg)](https://drive.google.com/file/d/1Mlpnx8ciUCCVbjGh-1CgRTjRSxIM_boC/view?usp=drive_link)

No login. On the first visit, click "Continue to Site" once (a notice from the
tunnel). The demo was recorded on the live site: waiting time is cut, and the
person asking is an AI voice.

## See it

| Speak a list in Hindi | It becomes tasks and reminders |
|---|---|
| ![Voice view answering in Hindi](docs/images/voice.jpg) | ![Two tasks saved from one Hindi sentence](docs/images/tasks.jpg) |
| **Ask your PDF, get the page number** | **Watch every step in the OVAT terminal** |
| ![Vault answer citing pages 2 and 3](docs/images/vault.jpg) | ![Terminal comparing the weather in two cities and adding a task](docs/images/terminal.jpg) |

**Skydive** sees and operates a real computer. Here it was asked to open
Wikipedia and show where the search box is:

![Skydive pointing at the Wikipedia search box](docs/images/skydive.jpg)

It works on a phone too: talk, control the computer by touch, or send a voice
note in your own voice.

![Voice, Skydive and the voice note dialog on a phone](docs/images/phone.jpg)

## Try this

1. Tap **Speak** and say: "I have to buy milk, pay the electricity bill, and
   remind me to call mom tomorrow at 6 pm." Then open **Tasks**.
2. Interrupt it while it talks, or ask in Hindi, Tamil or another Indian language.
3. Add a PDF in **Vault** and ask a question about it.
4. Start **Skydive** and say "Where is the search box?" One person at a time.
5. In **Tasks > Drafts > My voice**, hear a draft in your own voice.

## Sarvam Platform Stack

| Sarvam Product | How Sasayaku uses it |
|---|---|
| **Sarvam 105B** | Primary multilingual reasoning & tool-calling LLM (`sarvam-105b`), with local 4-bit OpenVINO **Sarvam-30B** offline fallback |
| **Token Factory** | Ultra-fast multimodal grounding (`qwen38-27b` non-thinking + `gemma4` Vision via `/v2/chat/completions`) for sub-second Skydive screen perception & diagram explanation |
| **Sarvam Prism** | Calibrated System-1 Decisions API (`sarvam-prism` / `clef` at `/v2/systemone`, `sarvam_voice/prism.py`) for Maker-Checker safety approvals & loop-free Skydive completion checks |
| **Saaras** | Live multilingual speech-to-text (`saaras:v4`, `codemix` mode across 11 Indian languages) with browser full-duplex barge-in (`duplex.js`) |
| **Bulbul** | Expressive streaming text-to-speech (`bulbul:v4-flash` / `bulbul:v3`) with emotion/pace/pitch controls & spoken number/date calibration (`expression.py`) |
| **Dictate** | Direct speech-to-formatted-text (`POST /v2/dictate`, `/api/dictate`, and `"dictate ..."` in Skydive) piped straight into native OS typing |
| **Mayura / Sarvam Translate** | Instant cross-lingual message drafting & translation across Indian scripts (`sarvam_voice/translate.py`) |
| **Document AI** | Invoice, bill & receipt extraction (`/doc-ai/v1/job/extract`, `doc_ai.py`) paired with a 250 MB / 5,000-page PDF Knowledge Vault (`books.py`) |
| **Content Studio** | Instant voice cloning (`/voices/clone`, `own_voice.py`): a draft becomes a voice note in the sender's own voice, in any of 11 languages. Live microphone only, with consent, and the sample is never stored |

Built on top, in this repo: parallel voice subagents (`swarm_voice.py`), Skydive
computer use for macOS, Windows and Android (`desktop_mcp.py`, `android_mcp.py`,
`chrome_mcp.py`), a browser-hosted OVAT terminal (`web_tui.py`) and a
tamper-evident audit log (`audit.py`).

## One link, many people

Everyone who opens the public link gets a private workspace
(`sarvam_voice/workspaces.py`): an own agent, chat, memory, tasks, Vault and
audit log, reached by a cookie of which only a hash is kept. The agent's tools
can open only that person's files and the public internet
(`sarvam_voice/sandbox.py`). The one shared desktop is driven by one person at a
time.

## Speed

Time from the request to the first sound, measured on 2026-12-29:

| Build | "Who are you?" | Four sentences on why the sky is blue |
|---|---:|---:|
| Before | 4.99 s | 2.24 s |
| After | 2.86 s | 1.61 s |

Both on the public link, typed questions, single runs. Two changes did most of it: ordinary spoken turns no
longer wait for the model to reason (first word after 1.0 to 1.4 s, against 1.7
to 5.3 s), and speech starts with the first finished sentence. Speech to text adds
0.4 to 2.2 s to a spoken question.

## What works

| You say or upload | It does |
|---|---|
| **Skydive Voice Control (macOS, Windows, Android)** | Sees your screen in real time, runs `<50ms` OS/browser shortcuts, native Set-of-Mark clicks (Apple Vision/AXUIElement/UIAutomation/Android UIAutomator), 200 WPM Unicode write-on typing, click-through screen write-on guidance bubbles (voice-customizable colors), and optional **Mute** silent action mode |
| **Phone ↔ Laptop & Android Control** | Pair your iPhone/iPad with your Mac/Windows laptop (automatically connecting both Skydive & OVAT Terminal), or connect an Android phone over USB/Wireless ADB for direct hands-free Android control |
| **OVAT Terminal + `!` Native Shell Mode** | Full browser-hosted OVAT TUI with `/` slash commands AND `!` direct OS shell (`!ls -la`, `!git status`; on the public link only a few safe commands) with 1-click "Ask OVAT" context sharing |
| **"Dictate ..."** (`Sarvam Dictate`) | Transcribes clean punctuated text via `/v2/dictate` and types it directly into the focused app |
| "मुझे आज दूध और सब्ज़ी लानी है, और बिजली का बिल भरना है।" | Splits the note into separate to-dos with priority reordering |
| "मुझे कल शाम छह बजे माँ को फ़ोन करने की याद दिलाना।" | Sets a reminder and speaks it automatically when due |
| "Send this to Priya in Tamil: I will be ten minutes late." | Translates the draft into Tamil with Sarvam Translate; never sends without confirmation |
| Photo or PDF of a bill | Reads amount and due date with Sarvam Document AI, says them back, and sets a reminder only after you confirm |
| Huge PDF textbook (up to 250 MB / 5,000+ pages) | Indexes every page locally in SQLite FTS5 (`sarvam_voice/books.py`), answers questions citing exact page numbers, and renders book diagrams to Token Factory Vision |
| Offline (`--offline` or Private Local mode) | Listens with local Whisper on GPU, thinks with local OpenVINO Sarvam-30B on GPU, and speaks locally with zero cloud calls |

### Languages tested end-to-end

Tested from synthetic speech input through Saaras STT, Sarvam 105B tool
calling, and Bulbul spoken reply: Hindi, English, Tamil, Telugu, Kannada,
Bengali, Marathi, Punjabi, Gujarati, and Malayalam.

## Architecture

1. **Listening:** Sarvam Saaras (`saaras:v4`, `codemix` mode) online, or
   OpenVINO Whisper (`large-v3-turbo` INT8 on GPU) offline.
2. **Thinking:** [OVAT](https://github.com/Lagmator22/ovat) runs the tool loop
   against Sarvam 105B online, or our 4-bit OpenVINO conversion of Sarvam-30B
   locally (the first OpenVINO conversion of Sarvam-30B we could find).
3. **Tools:** `sarvam_voice/tasks.py` runs as a local MCP server backed by
   SQLite (`tasks.db`). That process never receives `SARVAM_API_KEY`.
4. **Speaking:** Sarvam Bulbul (`bulbul:v4-flash` / `bulbul:v3`, or Sarvam's
   latest TTS model when `SARVAM_EARLY_TTS` is set in `.env`) online, streamed
   in a separate audio process so OVAT's screen does not crackle. Expression
   marks like `<whisper>` and `[LAUGH]` are stripped from the screen in
   `sarvam_voice/expression.py`. Offline, the Mac speaks with built-in `say`
   voices.
5. **Document AI & Translate:** `sarvam_voice/doc_ai.py` calls Sarvam Document
   AI Extract (`/doc-ai/v1/job/extract`) for bill photos/PDFs.
   `sarvam_voice/translate.py` calls Sarvam Translate (`/translate`) when
   drafting a message in another Indian language.

## Setup and run

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
.venv/bin/python scripts/set_key.py           # saves SARVAM_API_KEY to .env
.venv/bin/python -m sarvam_voice.server       # open http://localhost:8791
```

Set `VOICE_PORT` to use a different port (and `SARVAM_VOICE_SERVER` on the
client).

### Browser UI over SSH

If the models and API key live on another machine, `scripts/talk.sh` starts the
server over SSH, tunnels the port, and opens the browser locally.

### OVAT terminal app

```sh
scripts/ovat.sh                         # online (Sarvam 105B + Saaras + Bulbul)
scripts/ovat.sh workflow-pro.yml        # full agent: Books/Vision + Chrome tabs + Voice Swarm + Tasks
scripts/ovat.sh workflow-offline.yml    # local Sarvam-30B + Sarvam speech
scripts/ovat.sh --offline               # full offline (Whisper + Sarvam-30B + Mac say)
scripts/chrome_debug.sh                 # optional: launch Chrome on port 9222 so Sasayaku controls your live tabs
```

You can also force offline mode with `SARVAM_OFFLINE=1` or toggle it in the web
header. When Sarvam's API cannot be reached, the server switches to offline
mode automatically and shows the active mode on screen. In offline mode, no
requests are sent to Sarvam's API.

### Rate-limited public web demo (preparation)

`sarvam_voice/demo.py` and `demo/Dockerfile` prepare a hardened web version
with a hard daily rupee cap (`DEMO_DAILY_CAP_INR`, default Rs 25/day),
per-visitor turn and rate limits (`DEMO_VISITOR_TURNS=5`, `DEMO_VISITOR_RPM=3`),
per-visitor isolated SQLite stores, and no proxy or key exposure. See
`demo/README.md`.

### Tests

Tests require no API key and cost nothing:

```sh
.venv/bin/python -m pytest -q
```

## Sarvam-30B benchmarks (OpenVINO IR vs llama.cpp GGUF)

Measured on one Windows 11 AI PC (Intel Core Ultra 7 258V, Intel Arc 140V 16 GB
iGPU, 32 GB RAM), OpenVINO `2026.5.1`, `llama.cpp` b13721, same 256-token
prompt (64 output tokens, `temperature=0`, no prompt cache) and same 740-token
tool-call prompt (~25 output tokens), mean of 3 timed runs after 1 warmup.
Full commands and raw outputs are in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| Backend | Prompt t/s (256) | Output t/s (64) | TTFT (256) | Tool-call E2E (740 in -> 25 out) | Load time | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| **Our OpenVINO INT4 (GPU)** | **1,157.4** | 14.7 | **0.221 s** | **2.31 s** | 23.84 s | **18.52 GB** |
| `llama.cpp` OpenVINO GPU (GGUF `-ngl 99`) | 1,000.1 | 12.3 | 0.256 s | 2.49 s | 253.00 s | 20.47 GB |
| `llama.cpp` SYCL hybrid (GGUF `-ngl 99 -ncmoe 19`) | 104.6 | **30.0** | 2.501 s | 6.04 s | 92.41 s | 19.09 GB |
| `llama.cpp` CPU `-t 8` (GGUF) | 112.9 | 26.9 | 2.267 s | 7.80 s | **21.49 s** | 26.74 GB |
| Our OpenVINO INT4 (CPU) | 49.0 | 20.5 | 5.224 s | 16.66 s | 44.23 s | 26.78 GB |
| `llama.cpp` SYCL full GPU (`-ngl 99`) | — | — | — | Crashed (`0xC0000409`) | — | — |
| `llama.cpp` Vulkan (`-ngl 99` and partial `-ncmoe` splits) | — | — | — | OOM on `Vulkan0` | — | — |

Where our OpenVINO GPU build wins: prompt prefill (1,157.4 tok/s), TTFT
(0.221 s), end-to-end tool-call latency (2.31 s, 2.6x faster than SYCL hybrid
and 3.4x faster than CPU), GPU startup time (23.8 s vs 253.0 s), and peak RAM
(18.52 GB). No prompt cache was used; with one, later turns of a chat are
faster on every backend. Where it loses: decode throughput on long outputs (14.7 tok/s vs
30.0 tok/s on `llama.cpp` SYCL hybrid and 26.9 tok/s on `llama.cpp` CPU), and
CPU-only mode.

## Known problems

- **Local Sarvam-30B decode speed:** 14.7 output tok/s on Arc 140V GPU is slower
  than `llama.cpp` SYCL hybrid (30.0 tok/s) or CPU (26.9 tok/s) for long
  replies.
- **Local Sarvam-30B instruction following:** On mixed Hindi/English
  conversations, the 4-bit 30B model sometimes replies in Hindi to English
  requests, occasionally uses markdown lists despite instructions, and had one
  date slip ("tomorrow" saved one day late) in our 10-turn check.
- **Local Sarvam-30B and finished tasks:** offline, told in Hindi that a task is
  done, it sometimes just agrees and does not tick the to-do off. Say it again,
  or tick it on the page. Sarvam 105B online did this correctly in our tests.
- **News questions:** live questions are told to search first, but "today's
  headlines" can still come back vague. Weather and prices work better.
- **Live link:** it runs on one AI PC through a free tunnel and can be down for a
  few minutes. All visitors share one spending cap.
- **Voices:** the languages were tested with synthetic speech, one or a few
  requests each.
- **OpenVINO GenAI template limits:** OpenVINO GenAI 2026.5.1 mishandles past
  tool calls (filed upstream as `openvino.genai` #5499 and #5500), so
  `sarvam_voice/local_llm.py` renders prompts with Jinja2 directly.
- **Offline mode scope:** Document AI and Sarvam Translate require online mode.
  Offline TTS uses macOS `say` on the client Mac (or browser `speechSynthesis`
  in the web UI).
- **Memory budget:** Loading local Sarvam-30B peaks at ~18.5 GB on GPU (and
  ~26.8 GB on CPU); do not load two large models at once on a 32 GB machine.

## Cost

Every paid Sarvam call is estimated and logged in [CREDITS.md](CREDITS.md).
Calls stop automatically at the configured budget cap (`SARVAM_BUDGET_INR`, default Rs 450).

## License

MIT
