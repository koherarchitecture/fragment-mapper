# Fragment Mapper

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Koher](https://img.shields.io/badge/koher-tool-teal.svg)](https://koher.app)

See the structural relationships between your scattered text fragments.

**Part of [Koher](https://koher.app) -- AI handles language. Code handles judgement. Humans make decisions.**

---

## Quick Start

### Run Locally

```bash
git clone https://github.com/koherarchitecture/fragment-mapper.git
cd fragment-mapper
pip install -r backend/requirements.txt
cp config.env.example .env
# Edit .env: add your HF_TOKEN and OPENROUTER_API_KEY
PYTHONPATH=. uvicorn backend.main:app --reload --no-access-log
# Open http://localhost:8000
```

Requires Python 3.12+, a free [Hugging Face account](https://huggingface.co/) (for embedding), and an [OpenRouter API key](https://openrouter.ai/) (for narration).

---

## What It Does

Write text fragments. Get a structural map showing how they relate -- where they cluster, where they diverge, where they echo.

### Four Signals (Stage 1: Qualification)

| Signal | Method | What It Captures |
|--------|--------|------------------|
| **Embedding similarity** | HF Inference API (all-MiniLM-L6-v2) | Topical proximity -- shared vocabulary and concepts |
| **TF-IDF distinctiveness** | scikit-learn TfidfVectorizer | What makes each fragment unique within this set |
| **Sentiment polarity** | VADER (nltk) | Emotional temperature (-1 to +1 compound score) |
| **Lexical profile** | Pure Python | Writing character: question density, sentence length, vocabulary richness, hedging, first-person ratio |

### Six Rules (Stage 2: Deterministic Judgement)

| Rule | Signals Used | What It Finds |
|------|-------------|---------------|
| **Neighbours** | Embedding | Groups of mutual semantic similarity |
| **Strays** | Embedding | Fragments with no semantic neighbours |
| **Rifts** | Embedding + Sentiment + Lexical | Same topic, opposing emotional pull |
| **Forks** | Embedding + TF-IDF | Same topic, different emphasis/vocabulary |
| **Echoes** | Embedding + Sentiment + Lexical | Different topics, same voice and feeling |
| **Shifts** | Lexical profile | Voice shift -- markedly different writing character |

### Narration (Stage 3: Language)

Claude Haiku describes what the rules found. It cannot alter the counts or relationships. Observational, not prescriptive.

### Clarify: "I Disagree" (4 April 2026)

Each individual finding has an "I disagree" option. When the tool's reading does not match what you intended, you can push back:

1. Tap "I disagree" on any finding
2. The tool asks a targeted question specific to that rule type (e.g., "The tool sees these two fragments as disconnected. What connection did you intend?")
3. You articulate the missing connection
4. The tool re-runs the full Stage 1 pipeline on the combined text (original fragments + your clarification)
5. Stage 2 re-applies the same deterministic rules to the updated signals
6. You see the score changes numerically (e.g., "Semantic distance: 0.73 → 0.41")

The tool does not take your word for it. Your clarification is additional text for Stage 1 to read. If the connection you describe shows up in the combined text, the scores shift. If it does not, they stay. The architecture holds — AI qualifies the expanded input, code judges the new signals, language narrates what changed.

This means the student must articulate the connection in words. "They are connected" is not enough — you have to say how. That articulation is itself the work the tool was designed to provoke.

---

## Configuration

Two keys, in `.env` (copy from `config.env.example`) or in the environment:

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | Hugging Face API token for embedding (free account) |
| `OPENROUTER_API_KEY` | For Stage 3 narration (Claude Haiku via OpenRouter) |

### Nothing is recorded

There are no accounts, no cookies, no identifiers, no usage limits, no database and no admin panel. The server writes no file. It does not log request bodies or client addresses, and the commands above start uvicorn with `--no-access-log` so the request line (which carries the client IP) is not printed either. If you put a reverse proxy in front of it, that proxy has its own access log; switch it off there if you want the same property.

If you want to restrict who can use your copy, do that in front of the app (a reverse proxy with HTTP Basic auth, for example); the app itself holds no notion of a user.

---

## File Structure

```
fragment-mapper/
├── README.md                     # This file
├── LICENSE                       # MIT
├── config.env.example            # Configuration template
├── study.py                      # Study module (terminal walkthrough, no API needed)
├── Dockerfile                    # Container build
├── entrypoint.sh                 # Starts server
├── backend/
│   ├── main.py                   # FastAPI server
│   ├── narrator.py               # Stage 3 Haiku narrator
│   └── requirements.txt          # Python dependencies
├── frontend/
│   ├── index.html                # Full frontend
│   └── koher-ui.css              # Koher UI system
└── src/
    └── fragment_analyser.py      # Stage 1 signals + Stage 2 rules
```

---

## Architecture

This tool demonstrates the Koher three-layer architecture:

```
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1: Qualification                                     │
│  Four signals: embedding, TF-IDF, sentiment, lexical        │
│  Input: text fragments  Output: similarity matrices,        │
│         sentiment scores, lexical profiles                   │
│  Principle: AI reads language patterns                      │
└─────────────────────────────────────────────────────────────┘
                              |
┌─────────────────────────────────────────────────────────────┐
│  STAGE 2: Deterministic Rules                               │
│  Pure Python code -- no AI                                  │
│  Input: signal data  Output: structural findings            │
│  Six rules: neighbours, strays, rifts, forks, echoes,       │
│             shifts                                           │
│  Principle: Code handles judgement                           │
└─────────────────────────────────────────────────────────────┘
                              |
┌─────────────────────────────────────────────────────────────┐
│  STAGE 3: Language Interface                                │
│  Claude Haiku describes the findings                        │
│  Input: structural findings  Output: plain language          │
│         narrative                                            │
│  Principle: AI narrates decisions already made              │
└─────────────────────────────────────────────────────────────┘
```

**Why separate layers?**
- Stage 1 (AI): Good at pattern recognition across language
- Stage 2 (Code): Judgement is auditable, reproducible, explicit
- Stage 3 (AI): Good at narrating decisions already made

When you ask AI to "judge whether this is good," you lose auditability. When you separate the layers, you gain it back.

---

## Running Locally

### Requirements

- Python 3.12+
- A Hugging Face account (free) for embedding inference
- An OpenRouter account for Stage 3 narration

### Step 1: Get API Keys

**Hugging Face (free, no payment required):**
1. Create an account at [huggingface.co](https://huggingface.co/join)
2. Go to [Settings > Access Tokens](https://huggingface.co/settings/tokens)
3. Create a new token (read access is sufficient)
4. Copy the token — it starts with `hf_`

**OpenRouter (pay-as-you-go, pennies per analysis):**
1. Create an account at [openrouter.ai](https://openrouter.ai/)
2. Go to [Keys](https://openrouter.ai/keys)
3. Create a new key
4. Add a small credit balance ($5 is enough for thousands of analyses)
5. Copy the key — it starts with `sk-or-`

### Step 2: Install and Run

```bash
# Clone the repository
git clone https://github.com/koherarchitecture/fragment-mapper.git
cd fragment-mapper

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r backend/requirements.txt

# Download the VADER sentiment lexicon (about 1 MB, one-time)
python -c "import nltk; nltk.download('vader_lexicon')"

# Create your configuration
cp config.env.example .env
```

### Step 3: Add Your Keys

Open `.env` in a text editor and paste your keys:

```env
HF_TOKEN=hf_your_token_here
OPENROUTER_API_KEY=sk-or-your_key_here
```

### Step 4: Start the Server

```bash
PYTHONPATH=. uvicorn backend.main:app --reload --no-access-log
```

Open `http://localhost:8000` in your browser. Write at least three fragments separated by blank lines and click "Map my fragments."

### Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Activate venv: `source .venv/bin/activate` |
| `RuntimeError: HF_TOKEN is required` | Add your token to `.env` |
| Analysis returns 500 | Check your HF_TOKEN is valid at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| Narrative says "unavailable" | Check your OPENROUTER_API_KEY has credit |
| `VADER lexicon not found` | Run `python -c "import nltk; nltk.download('vader_lexicon')"` |

---

## Study Module

The study module (`study.py`) is a terminal walkthrough designed for design students. It explains how the tool works step by step, with live examples. No API keys required.

```bash
python study.py              # Full walkthrough (recommended first time)
python study.py --stage 1    # Stage 1: The four signals
python study.py --stage 2    # Stage 2: The six rules
python study.py --stage 3    # Stage 3: The narrator
python study.py --explore    # Interactive fragment explorer
```

**What each stage covers:**
- **Stage 1:** Shows actual similarity matrices, TF-IDF keywords, sentiment scores, and lexical profiles for five example fragments. Explains what each signal captures and why.
- **Stage 2:** Fires all six rules live, showing thresholds, scores, and which rules activate. Every finding is traceable to a constant in the source code.
- **Stage 3:** Explains the narrator's constraints — what it receives, what it cannot do, why language comes last.
- **Explorer:** Enter your own fragments and see the rules fire in real time (uses TF-IDF as a similarity proxy so no API key is needed).

**Design principles:**
- Written for design students, not computer scientists
- Explains WHY each step exists, not just WHAT it does
- All examples run locally with pre-computed data
- Shows actual scores and thresholds — no hand-waving

### Experiment

After running the study module, try changing a threshold in `src/fragment_analyser.py`:

```python
# Change this from 0.50 to 0.30 and re-run study.py --stage 2
NEIGHBOUR_THRESHOLD = 0.50
```

The rules change. Different fragments cluster. The structure shifts. This is the separation at work — the thresholds are the judgement, and you can see them.

### Docker

```bash
# Build
docker build -t fragment-mapper .

# Run
docker run -p 8000:8000 \
  -e HF_TOKEN=your_hf_token \
  -e OPENROUTER_API_KEY=your_key \
  fragment-mapper
```

### Docker Compose

```yaml
version: '3.8'
services:
  fragment-mapper:
    build: .
    ports:
      - "8000:8000"
    environment:
      - HF_TOKEN=${HF_TOKEN}
      - OPENROUTER_API_KEY=${OPENROUTER_API_KEY}
```

---

## Stage 2 Rules

The judgement logic lives in `src/fragment_analyser.py`. It is pure Python -- no AI, no network calls, no randomness.

**Thresholds:**
```python
# Rule 1: Neighbours (agglomerative clustering)
NEIGHBOUR_THRESHOLD = 0.50

# Rule 2: Strays (max similarity below threshold)
STRAY_THRESHOLD = 0.20

# Rule 3: Rifts (topical similarity + opposing sentiment/lexical opposition)
RIFT_SIM_THRESHOLD = 0.35
RIFT_SENTIMENT_DELTA = 0.40

# Rule 4: Forks (high embedding similarity + low TF-IDF similarity)
FORK_EMBED_THRESHOLD = 0.40
FORK_TFIDF_THRESHOLD = 0.15

# Rule 5: Echoes (low embedding similarity + close sentiment + shared lexical traits)
ECHO_EMBED_MAX = 0.25
ECHO_SENTIMENT_WINDOW = 0.15

# Rule 6: Shifts (lexical profile > 1.5 std devs from centroid)
SHIFT_OUTLIER_THRESHOLD = 1.5
```

---

## API Endpoints

### Core Endpoints

#### `POST /api/analyse`

Analyse text fragments and return structural findings with narration.

**Request:**
```json
{
  "fragments": [
    "The screen flattens what was meant to be spatial.",
    "Paper forces a different kind of attention.",
    "Students learn more from confusion than from clarity."
  ]
}
```

**Response:**
```json
{
  "analysis": {
    "fragment_count": 3,
    "neighbours": [[0, 1]],
    "strays": [2],
    "rifts": [],
    "forks": [],
    "echoes": [],
    "shifts": []
  },
  "narrative": "Fragments 1 and 2 orbit the same territory..."
}
```

#### `POST /api/analyse/stream`

Same as above, but streams the narration via Server-Sent Events.

#### `GET /health`

Reports whether the analyser and narrator are loaded.

---

## Cost Analysis (Haiku Stage 3)

| Scale | Analyses/month | Cost |
|-------|----------------|------|
| Small class (25 x 3) | 75 | ~$0.38 |
| Weekly (100/week) | 400 | ~$2.00 |
| Daily (100/day) | 3,000 | ~$15.00 |

Embedding via Hugging Face Inference API is free.

---

## Licence

MIT -- use it, modify it, ship it.

---

## Part of Koher

This tool demonstrates the Koher architecture: AI handles language, code handles judgement, humans make decisions.

- **Website:** [koher.app](https://koher.app)
- **All tools:** [github.com/koherarchitecture](https://github.com/koherarchitecture)
