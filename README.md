# sarvam-ovat-voice

A voice agent for everyday tasks that speaks Indian languages, built for the
Sarvam Year-End Hackathon ("Stop Procrastinating" track).

**Status: work in progress.** What exists today:

- **Saaras** (`saaras:v4`) turns speech into text and detects the language.
- **OVAT's agent** ([OpenVINO Agentic Toolkit](https://github.com/Lagmator22/ovat))
  runs the conversation, with **Sarvam 105B** as its model.
- **Bulbul** (`bulbul:v4-flash`, `bulbul:v3` for other languages) speaks the reply.

Planned, not done yet: Sarvam-30B running locally through OpenVINO so the agent
works offline, and tools for to-dos, reminders and Hindi messages.

## Run it

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
.venv/bin/python scripts/set_key.py           # asks for your Sarvam API key
.venv/bin/python -m sarvam_voice.server       # then open http://localhost:8765
```

If the agent runs on another machine, `scripts/talk.sh` starts it over SSH and
opens the page locally. The browser handles the microphone and speaker.

Tests need no key and cost nothing: `python -m pytest`.

## Cost

Every paid call is priced and logged ([CREDITS.md](CREDITS.md)). Calls stop at
Rs 300 (`SARVAM_BUDGET_INR`).

## License

MIT
