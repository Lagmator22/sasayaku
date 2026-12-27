---
title: Sasayaku
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Sasayaku — Indian-Language Voice Agent on OVAT

Live browser-hosted **OVAT Terminal (`/`)** and **Chat UI (`/classic`)** powered by Sarvam AI (`sarvam-105b`, Saaras v4 codemix STT, Bulbul v4 TTS, Sarvam Translate, Sarvam Document AI, and Gemma 4 Vision), with:

- Full-duplex hands-free voice (450 ms pre-roll PCM + echo-safe barge-in + sentence-chunked streaming TTS)
- Multi-file 250 MB PDF textbook RAG (1,000+ page books indexed page-by-page with exact page citations)
- Multi-image Vision & bill scanning
- Live 3-tier web search (`web_search`, `web_fetch`) & headless Chromium automation (`chrome_search_site`, `chrome_open_tab`, `chrome_fill_form`)
- To-dos, IST reminders, and translated WhatsApp message drafts

GitHub repository (including local OpenVINO Sarvam-30B offline mode and benchmarks): https://github.com/Lagmator22/sasayaku
