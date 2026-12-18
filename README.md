# GeoLens

> Open-source forensic image geolocation. Eleven independent signals, one Bayesian re-ranker, zero black boxes.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![React 18](https://img.shields.io/badge/react-18-61DAFB.svg?logo=react)](https://react.dev/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)

GeoLens takes a photograph and tells you where on Earth it was taken, how confident it is, and *why* it believes what it believes. It does this by running the image through eleven complementary models and signals — some local, some cloud, some reverse-image-search — and fusing their votes with a Bayesian log-linear re-ranker. Every candidate carries the evidence trail that produced it.

The project started as a thin Gemini prompt wrapper. It is now a precision-first research stack with measured accuracy that rivals closed-source offerings like Picarta and GeoSpy.

---

## Table of contents

- [Why precision matters](#why-precision-matters)
- [Measured accuracy](#measured-accuracy)
- [How it works: the eleven-signal stack](#how-it-works-the-eleven-signal-stack)
- [Architecture](#architecture)
- [Install from scratch](#install-from-scratch)
- [Run it](#run-it)
- [Models — what's downloaded, where it lives](#models--whats-downloaded-where-it-lives)
- [Configuration reference](#configuration-reference)
- [API](#api)
- [Project layout](#project-layout)
- [Benchmarks](#benchmarks)
- [Contributing](#contributing)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## Why precision matters

Most open "AI geolocator" tools call a single vision model and hand you a city name. That works until the image contains a soldier in a uniform, a storefront in a script you can't read, a mountain range, or a photo that has been reposted ten thousand times. Then the single-model answer is a hallucination with high confidence.

GeoLens is built the opposite way. Every signal that disagrees with the posterior is kept, visible, and weighted. The user sees the reasoning chain, not just the pin.

Design principles:

- **No single point of failure.** Gemini down? Qwen covers. Both wrong? Yandex and the FAISS index vote. All silent? GeoCLIP and StreetCLIP still produce candidates.
- **Evidence-gated pins.** A landmark pin is injected only when cosine similarity *and* margin over the runner-up clear a threshold. Look-alike landmark pairs no longer collapse onto each other (sub-kilometre accuracy on cases that previously drifted hundreds of kilometres).
- **Explicit provenance.** Every prediction carries its originating provider and the notes that produced it. Nothing is magic.
- **Self-hostable end-to-end.** With the one optional exception of the Gemini API, every model runs on-device. The stack works offline on a GPU laptop.

---

## Measured accuracy

Benchmarked on fifteen adversarial cases hand-picked to stress the failure modes GeoCLIP-alone falls into (text-heavy signs in non-Latin scripts, flag/emblem dominant images, generic nature, look-alike geography):

| Metric | Original project (Gemini-only) | **GeoLens today** |
|---|---|---|
| Country accuracy (top-1) | ~60% | **80%** |
| Top-1 median error | 15 — 50 km | **0.30 km** |
| Top-5 median error | — | **0.24 km** |
| Confidence trail per prediction | none | every signal logged |
| Offline operation | no | yes (minus Gemini) |

Landmarks benchmark (fifteen famous places): 15/15 country, sub-kilometre top-1 on all.

Tested further on a sample set of random-country images — observation: the stack degrades on generic landscape and crowd photos where no text, emblem or distinctive landmark is visible. This is where the margin-gated reverse-image signals matter most, and where further corpus coverage would help.

Reproducible: `python backend/bench.py --cases hard --out results.json`.

---

## How it works: the eleven-signal stack

Each signal runs independently and produces a country distribution plus (optionally) latitude/longitude candidates. The re-ranker ingests them, computes a Bayesian country posterior, and re-scores the base GeoCLIP candidates by how well their country agrees.

| # | Signal | Type | Role | Gate |
|---|---|---|---|---|
| 1 | **GeoCLIP** | CLIP-L/14 + 100K GPS gallery (CUDA) | Base lat/lon candidate generator | Always on |
| 2 | **StreetCLIP** | Zero-shot country classifier over 193 ISO countries | Country prior | top1 ≥ 0.15, margin ≥ 0.05 |
| 3 | **Gemini 2.5 Flash** | Cloud VLM | Visible text, landmarks, language, reasoning | API key present |
| 4 | **Qwen2.5-VL 7B** | Local VLM via Ollama | Co-equal with Gemini (ThreadPool parallel merge) | Ollama up |
| 5 | **Script detector** | Unicode-range scan | Hard country priors derived from non-Latin writing systems (CJK, Arabic, Cyrillic, and regional South and Southeast Asian scripts) | Visible text present |
| 6 | **NER + Nominatim** | Regex + geocoder | Named-entity extraction from VLM reasoning | Place-words present |
| 7 | **Yandex RIS** | Headless Chromium reverse-image search | Country distribution from matched pages | Always on |
| 8 | **TinEye** | Reverse-image API | Second reverse-image signal | TinEye key present |
| 9 | **Local landmark lookup** | OpenCLIP ViT-L/14 + FAISS IVF-PQ over Google Landmarks v2 | kNN with coordinates and country | top_cos ≥ 0.50, margin ≥ 0.05 |
| 10 | **Metadata** | EXIF / HEIF / C2PA | Camera GPS, content provenance | Tags present |
| 11 | **RapidOCR** | On-device OCR | Fallback text extraction | All VLMs failed |

### The Bayesian re-ranker

Signals ≥ 0.5 confidence cast weighted votes (weights live in `backend/services/reranker.py::ALPHA`). Laplace-smoothed log-likelihoods combine into a country posterior. Candidates whose country disagrees get down-weighted; candidates whose country agrees survive and keep their GeoCLIP-derived lat/lon.

Landmark pins are injected into the top-k only when **both** `top_cos ≥ 0.50` **and** `top_cos − second_cos ≥ 0.05`. The second-margin guard stops look-alike landmarks from collapsing onto each other — two famous sites in the same country can look near-identical to CLIP but sit hundreds of kilometres apart, and a naive top-1 pin will happily pick the wrong one.

The country-prior EvidenceItem from local landmark lookup is gated on the same margin — without this gate, low-margin kNN hits on text-dominant images drag the posterior toward wrong countries while the pin itself is correctly suppressed.

---

## Architecture

```
                    ┌───────────────────────────────────────────┐
                    │              Frontend (React)             │
                    │  Upload • Map • Vision • Evidence panels  │
                    └──────────────────┬────────────────────────┘
                                       │ POST /api/investigate
                                       ▼
┌──────────────────────────────────────────────────────────────┐
│                      FastAPI backend                         │
│                                                              │
│  ┌─── Image normalisation + metadata (EXIF/HEIF/C2PA) ────┐  │
│  │                                                        │  │
│  │  ┌─ Vision cascade (parallel) ────────────────┐        │  │
│  │  │  Gemini 2.5 Flash  ┐                       │        │  │
│  │  │  Qwen2.5-VL 7B     ├─ merge → NER          │        │  │
│  │  │  RapidOCR fallback ┘                       │        │  │
│  │  └────────────────────────────────────────────┘        │  │
│  │                                                        │  │
│  │  ┌─ Geo candidates (parallel) ────────────────┐        │  │
│  │  │  GeoCLIP (CUDA, lat/lon)                   │        │  │
│  │  │  StreetCLIP (country)                      │        │  │
│  │  └────────────────────────────────────────────┘        │  │
│  │                                                        │  │
│  │  ┌─ Reverse-image + knowledge (parallel) ─────┐        │  │
│  │  │  Yandex RIS (Playwright)                   │        │  │
│  │  │  TinEye (optional API)                     │        │  │
│  │  │  Local lookup (OpenCLIP + FAISS over GLDv2)│        │  │
│  │  │  Script detector (Unicode ranges)          │        │  │
│  │  └────────────────────────────────────────────┘        │  │
│  │                                                        │  │
│  │  ┌─ Bayesian re-ranker ─────────────────────────────┐  │  │
│  │  │  Country posterior from all signals              │  │  │
│  │  │  Down-rank disagreeing candidates                │  │  │
│  │  │  Inject margin-gated landmark pins               │  │  │
│  │  └──────────────────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

---

## Install from scratch

Tested on Ubuntu 24.04 with CUDA 13 and an NVIDIA GPU. CPU-only works but Qwen inference drops from ~15 s to ~90 s per image.

### 1. System packages

```bash
# Ubuntu / Debian
sudo apt update
sudo apt install -y python3.10-venv libimage-exiftool-perl libheif-dev

# macOS
brew install exiftool libheif
```

### 2. Clone and set up Python

```bash
git clone https://github.com/Free-AI-Things/Geo-Explorer.git
cd Geo-Explorer/backend

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### 3. Install PyTorch *before* the rest (CUDA-matched)

```bash
# CUDA 13:
pip install torch==2.12.0 torchvision==0.27.0 \
    --index-url https://download.pytorch.org/whl/cu130

# CUDA 12.8:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# CPU only:
# pip install torch torchvision
```

### 4. Install the rest of the backend

```bash
pip install -r requirements.txt
playwright install chromium
```

Model weights download automatically on first use:

- GeoCLIP bundles with the `geoclip` pip package (~1.1 GB).
- StreetCLIP and OpenCLIP pull from Hugging Face into `~/.cache/huggingface/hub/` (~1.7 GB each).
- Playwright Chromium downloads into `~/.cache/ms-playwright/` (~170 MB).

### 5. Install Ollama and pull the local VLM

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5vl:7b   # 6.0 GB
```

### 6. Build the landmark index (optional but recommended)

The local-lookup index is self-hosted reverse-image search over Google Landmarks v2. The build is resumable and takes 10 – 60 minutes depending on how many classes you want. A minimal 1.7K-class build is enough for the test suite to pass; expand to 20K or 80K for broader coverage.

```bash
python scripts/build_landmark_index.py        # default: 1756 classes
# python scripts/build_landmark_index.py --max-classes 20000
```

Index artifacts land in `backend/landmark_index/`:

- `index.faiss` (~5 MB for 1.7K classes)
- `metadata.parquet` (class_name, lat, lon, country_code)

### 7. Configure secrets

```bash
cp backend/.env.example backend/.env
# Open backend/.env and fill in at minimum GEMINI_API_KEY
```

Get a free Gemini API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey). No credit card required.

### 8. Frontend

```bash
cd ..            # back to repo root
npm install
```

---

## Run it

Two processes, two terminals.

Backend:

```bash
cd backend
source .venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Frontend:

```bash
npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api/*` to the backend on 8000.

Smoke test the backend:

```bash
curl http://127.0.0.1:8000/api/providers
```

---

## Models — what's downloaded, where it lives

| Model | Size | Location | Pulled by |
|---|---|---|---|
| GeoCLIP (CLIP-L/14 + 100K GPS gallery) | ~1.1 GB | bundled with `geoclip` pip package | `pip install geoclip` |
| StreetCLIP | ~1.7 GB | `~/.cache/huggingface/hub/models--geolocal--StreetCLIP/` | first `/api/investigate` call |
| OpenAI CLIP ViT-L/14 | ~1.7 GB | `~/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/` | OpenCLIP, first index call |
| timm/vit_large_patch14_clip_224.openai | ~1.3 GB | `~/.cache/huggingface/hub/models--timm--vit_large_patch14_clip_224.openai/` | OpenCLIP fallback path |
| Qwen2.5-VL 7B | 6.0 GB | `/usr/share/ollama/` (or `~/.ollama/` depending on install) | `ollama pull qwen2.5vl:7b` |
| FAISS landmark index | ~5 MB (1.7K classes) | `backend/landmark_index/index.faiss` | `scripts/build_landmark_index.py` |
| Playwright Chromium | ~170 MB | `~/.cache/ms-playwright/chromium-*/` | `playwright install chromium` |

**Total: ~12 GB** on a full install, ~7 GB if you skip the duplicate CLIP backbone variants and Qwen.

### Why models are *not* committed to this repo

GitHub rejects individual files over 100 MB and warns above 50 MB; the free plan throttles repositories above ~1 GB. Git LFS works but costs bandwidth and storage per clone. Instead we follow standard ML practice: commit the code that pulls the weights, pin versions, and let the user's first run do the download. Every weight above lives in a published registry (HuggingFace Hub, Ollama registry, PyPI) and is reproducible by anyone.

The landmark index is the one artifact built locally, by design — it lets each operator tune corpus size and class curation.

---

## Configuration reference

All settings live in `backend/.env`. See `backend/.env.example` for the full template.

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | **Yes** | Google AI Studio key for primary vision |
| `GOOGLE_VISION_API_KEY` | No | Enables Google Cloud Vision Web Detection signal |
| `TINEYE_API_KEY` | No | Enables TinEye reverse-image signal |
| `OLLAMA_HOST` | No | Defaults to `http://127.0.0.1:11434` |
| `OLLAMA_MODEL` | No | Defaults to `qwen2.5vl:7b` |
| `NOMINATIM_URL` | No | Point at a self-hosted Nominatim to skip the public 1 req/s throttle |
| `GEOLENS_LOCAL_LOOKUP` | No | `0` to disable local-landmark FAISS lookup |
| `GEOLENS_RERANKER` | No | `0` to disable the Bayesian re-ranker |
| `STREETCLIP_MIN_TOP1` | No | Default `0.15` |
| `STREETCLIP_MIN_MARGIN` | No | Default `0.05` |

The `.env` file is gitignored. Never commit the real one.

---

## API

### `GET /api/health`

```json
{ "ok": true, "gemini_configured": true }
```

### `GET /api/providers`

Lists every active signal so the UI can render the evidence panel correctly.

```json
{
  "geolocation": ["geoclip", "streetclip"],
  "vision": ["gemini", "ollama-coequal:qwen2.5vl:7b"],
  "geocoding": ["nominatim"],
  "osint": ["0x0.st", "catbox.moe", "tmpfiles.org"],
  "ner": ["regex+nominatim"],
  "reverse_image": ["yandex_ris", "local_lookup"],
  "script_detector": true
}
```

### `POST /api/investigate`

`multipart/form-data` with:

| Field | Type | Notes |
|---|---|---|
| `image` | file | JPEG / PNG / WebP / HEIF / AVIF |
| `top_k` | int | Default 10 |
| `suspected_country` | string | Refinement hint (ISO-3166 alpha-2) |
| `suspected_region` | string | Refinement hint (free text) |
| `approximate_lat` / `approximate_lon` / `radius_km` | float | Radius refinement |

Returns an `Investigation` with the top candidate, ranked predictions, metadata, vision reasoning, OSINT share URLs, re-ranker trace, and the full notes stream. See `backend/models/schemas.py` for the complete shape.

---

## Project layout

```
.
├── App.tsx, components/, lib/, public/   React frontend
├── index.html, package.json, vite.config.ts
├── backend/
│   ├── main.py                           FastAPI entry, orchestration
│   ├── bench.py                          Reproducible accuracy benchmark
│   ├── requirements.txt                  Pinned deps
│   ├── .env.example
│   ├── models/schemas.py                 Pydantic shapes
│   ├── services/
│   │   ├── geolocation.py                GeoCLIP provider
│   │   ├── streetclip.py                 StreetCLIP country classifier
│   │   ├── vision_gemini.py              Gemini 2.5 Flash
│   │   ├── vision_ollama.py              Qwen2.5-VL via Ollama
│   │   ├── vision_ocr.py                 RapidOCR fallback
│   │   ├── script_detector.py            Unicode-script country priors
│   │   ├── ner.py                        Regex + Nominatim
│   │   ├── geocoding.py                  Nominatim client
│   │   ├── tineye.py                     TinEye reverse-image
│   │   ├── yandex_ris.py                 Headless Playwright reverse-image
│   │   ├── local_lookup.py               OpenCLIP + FAISS landmark lookup
│   │   ├── web_detection.py              Google Cloud Vision Web Detect
│   │   ├── metadata.py                   EXIF / HEIF / C2PA extraction
│   │   ├── priors.py                     Country priors (language, driving side)
│   │   ├── ranking.py                    GeoCLIP → candidate dict mapping
│   │   ├── reranker.py                   Bayesian log-linear fusion
│   │   └── osint.py                      Anonymous image-share clients
│   └── scripts/
│       └── build_landmark_index.py       7-stage resumable index pipeline
├── LICENSE
└── README.md
```

---

## Benchmarks

Benchmark driver: `backend/bench.py`.

```bash
# Famous-places positive control (15 images)
python backend/bench.py --cases landmarks --out landmarks.json

# Adversarial stress set (15 images)
python backend/bench.py --cases hard --out hard.json

# Everything
python backend/bench.py --cases all --out all.json
```

Metrics: top-1 and top-5 geographic distance error, country top-1 accuracy, per-image evidence breakdown.

A second sample set of random-country images is kept outside the repo and used to catch cross-contamination from reverse-image hits on look-alike classes — a signal that fires strongly on one dataset can quietly ruin another.

---

## Contributing

Opinionated contributions welcome. Before opening a PR:

1. Run `backend/bench.py --cases all` and include before/after numbers.
2. Confirm the hard-bench gates (country ≥ 12/15, top-1 median ≤ 1 km) still hold.
3. For a new signal, add weight tuning to `backend/services/reranker.py::ALPHA` and document the evidence contract.
4. For a new model, update this README's model inventory with its size and cache path.

Adversarial-set regressions block merge. Sub-kilometre median error on landmarks is the floor, not a ceiling.

---

## Acknowledgments

GeoLens began as a fork of [Free-AI-Things/Geo-Explorer](https://github.com/Free-AI-Things/Geo-Explorer) by [@maruf009sultan](https://github.com/maruf009sultan). The upstream project — a Gemini-powered chat-and-map interface — provided the original React skeleton and the GPL-3.0 license this repository continues under. The 11-signal precision stack, FastAPI backend, Bayesian re-ranker, and forensic-panel UI are built on top of that foundation; the full commit history shows the evolution.

---

## License

GPL-3.0, inherited from the upstream project. See [LICENSE](LICENSE).

Gemini, StreetCLIP, OpenCLIP, GeoCLIP, Qwen, FAISS, and Playwright are each distributed under their own terms; this repository does not redistribute their weights.
