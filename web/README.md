# Financial Research Agent, web version

A plain HTML page and a FastAPI server, made to run on Vercel. The agent, its
prompt and its tools are the same as the Streamlit version in `../src`.

    public/           the page (HTML, CSS, JavaScript)
    app.py            the server: takes a question, sends live steps and the answer
    agent.py          model choice, prompt, error messages
    tools.py          stock data, web search, research, PDF search
    dev.py            runs everything on your PC
    tests/            free offline tests

The server remembers nothing. The browser sends the recent chat and the PDF
text with each question, so visitors never share data.

Gemini Flash-Lite answers first because its free limit is the largest. If it
fails or runs out, Groq takes over for that call. See `get_llm` in `agent.py`.

## Run it on your PC (PowerShell, from this folder)

    py -3.11 -m venv venv
    venv\Scripts\python.exe -m pip install -r requirements-dev.txt
    venv\Scripts\python.exe -m pytest -q
    venv\Scripts\python.exe dev.py

Then open http://localhost:8000. Keys are read from `../.env`.

## Deploy

1. On Vercel, import the GitHub repo and set **Root Directory** to `web`.
2. Add `GOOGLE_API_KEY`, `GROQ_API_KEY` and `SERPER_API_KEY` (and `FIRECRAWL_API_KEY` if you use
   it) under Environment Variables.
3. Deploy, then open `/api/health`. The keys you added should say `true`.

## Look after it

Every question writes one log line starting with `{"event": "question"`. In
Vercel's Logs, search for `"outcome"`: anything other than `ok` is a failure,
and its `id` finds the full error.

To change a package, edit `requirements.in`, then run
`uv pip compile --universal --python-version 3.11 --no-annotate requirements.in -o requirements.txt`
