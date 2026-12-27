# OvaGuide · PCOS in plain language

[**Open OvaGuide ↗**](https://meetskull001.github.io/PCOS-DETECTION-USING-AI-CHAT-BOT/)

A free educational website with 16 sourced answers, five topic filters and a printable appointment checklist. It provides general information and cannot diagnose PCOS, assess a person's symptoms or prescribe treatment.

## How it works

The public site lives in [docs](docs/). Plain JavaScript matches search terms to a fixed set of questions and answers in [library.js](docs/library.js). The library links to the [World Health Organization](https://www.who.int/news-room/fact-sheets/detail/polycystic-ovary-syndrome), [NHS](https://www.nhs.uk/conditions/polyendocrine-metabolic-ovarian-syndrome-pmos/) and [Office on Women's Health](https://www.womenshealth.gov/a-z-topics/polycystic-ovary-syndrome).

Default searches and checklist selections stay in the browser. The site has no analytics or accounts. Choosing **Send to Mistral** sends the current question through the Render server to Mistral. Avoid personal information. Fonts and illustrations are hosted with the site. GitHub Pages receives regular page requests, and opening an external reference takes you to that service.

## Run locally

From the project root, run the following and open [localhost:8000](http://localhost:8000).

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Publish from the `main` branch and `/docs` folder in Settings → Pages. The static website needs no API key or build step. DM Sans and Fraunces are bundled with their [font licenses](docs/fonts/).

## Optional Mistral search

The Render web service runs [engine/app.py](engine/app.py). It compares normalized Mistral embeddings with cosine similarity and asks Ministral 8B to generate a plain-language response grounded in the closest FAQ entries. Generated replies can contain errors. If the chat model is unavailable, the server falls back to embedding similarity. AI replies are labeled and shown alongside source links and expandable guide entries. The server permits two generation attempts per 61 seconds and uses the guide during cooldowns. The application does not log question text. Hosting and inference providers apply their own data policies.

Set MISTRAL_API_KEY as a server environment variable, install Gunicorn and start from the repository root.

```sh
gunicorn --workers 1 --threads 4 --timeout 70 --bind 0.0.0.0:$PORT engine.app:application
```

The API allows the profile’s GitHub Pages origin. In-memory limits allow six searches per minute and sixty per hour per process. A restart resets them. The API is public and these limits are not an account spending cap. GET /health checks configuration. POST /query accepts a JSON object with a question string. Private search remains available during service outages.

## Earlier prototype

The Python, data and front-end files at the repository root belong to the earlier experimental chatbot. They are separate from the public site. The Python prototype expects `MISTRAL_API_KEY` in the server environment. Keep credentials out of source control. Never submit personal medical details to the experimental backend.
