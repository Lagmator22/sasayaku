# Sasayaku

A voice agent for everyday tasks that speaks Indian languages, built for the
Sarvam Year-End Hackathon ("Stop Procrastinating" track).

[Demo video (15 s)](https://drive.google.com/file/d/1yOoNErl4w83LYCIVXOUBPwc_8qmE-pkU/view?usp=sharing) ·
[Sarvam-30B for OpenVINO](https://huggingface.co/lagmator22/sarvam-30b-int4-ov) ·
[OVAT](https://github.com/Lagmator22/ovat)

**Status: work in progress.** Speak, and it gets the task done:

| You say | It does |
|---|---|
| "मुझे आज दूध और सब्ज़ी लानी है, और बिजली का बिल भरना है।" | Splits the note into separate to-dos |
| "मुझे कल शाम छह बजे माँ को फ़ोन करने की याद दिलाना।" | Sets a reminder and speaks it when it is due (while the page is open) |
| "प्रिया को मैसेज लिखो कि मैं दस मिनट देर से पहुँचूँगा।" | Drafts the message. You check it and send it from WhatsApp |
| "बिजली का बिल भर दिया है।" | Finds that to-do and ticks it off |

## How it works

1. **Saaras** (`saaras:v4`) turns speech into text and detects the language.
2. **[OVAT](https://github.com/Lagmator22/ovat)**, the OpenVINO Agentic Toolkit,
   runs the agent loop with **Sarvam 105B** and calls the task tools.
3. The tools (`sarvam_voice/tasks.py`) are a local MCP server. Tasks stay in a
   SQLite file on your machine, and that process never gets the API key.
4. **Bulbul** (`bulbul:v4-flash`, and `bulbul:v3` for more languages) speaks
   the reply in the language you used.

5. **Pictures** dropped into OVAT's terminal app go to Gemma 4 on Sarvam's
   **Token Factory**, because Sarvam 105B cannot see.
6. With an early-access voice, the model can also laugh, whisper or shout. The
   marks for that never show on screen (`sarvam_voice/expression.py`).

Tried from speech to spoken reply with synthetic test voices, one or more
requests each: Hindi, English, Tamil, Telugu, Kannada, Bengali and Marathi.

**Sarvam-30B on OpenVINO:** `convert/` exports the model to 4-bit OpenVINO IR
([download it](https://huggingface.co/lagmator22/sarvam-30b-int4-ov)),
which `optimum-intel` 2.4.1 cannot do. It runs on an Intel Core Ultra 7 258V
(32 GB) and calls these tools. Still in progress: its spoken replies repeat
earlier ones, and speech without internet is not in the app yet.

## Run it

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
.venv/bin/python scripts/set_key.py           # asks for your Sarvam API key
.venv/bin/python -m sarvam_voice.server       # then open http://localhost:8791
```

If the agent runs on another machine, `scripts/talk.sh` starts it over SSH and
opens the page locally. The browser handles the microphone and speaker.

### In OVAT's own terminal app

`scripts/ovat.sh` runs OVAT here while the models and the API key stay on the
other machine. **Ctrl+R** listens with Saaras instead of Whisper, and Bulbul
reads the replies out. `scripts/ovat.sh workflow-offline.yml` uses Sarvam-30B
running on the AI PC through OpenVINO; speech still goes through Sarvam's API.

Tests need no key and cost nothing: `python -m pytest`.

## Cost

Every paid call is priced and logged ([CREDITS.md](CREDITS.md)). Calls stop at
Rs 300 (`SARVAM_BUDGET_INR`).

## License

MIT
