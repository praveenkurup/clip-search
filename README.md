# 🔍 CLIP Image & Document Search

A desktop application that lets you **semantically search your local images and documents using natural language** — powered by OpenAI's CLIP model, ChromaDB vector storage, and a clean PyQt5 GUI.

> *"Find photos from my Paris trip"* or *"quarterly report about revenue"* — no tags, no filenames, just plain English.

---

## ✨ Features

- **Multimodal search** — query across images *and* documents (PDF, DOCX, TXT) in a single search
- **Natural language queries** — uses CLIP's shared vision-language embedding space to match meaning, not keywords
- **Reciprocal Rank Fusion (RRF)** — fuses results from two embedding channels (content + metadata) for more robust ranking
- **EXIF-aware metadata search** — image embeddings are enriched with resolution, GPS location, capture date, and file size
- **Persistent vector store** — ChromaDB persists embeddings to disk so re-indexing is skipped on subsequent runs
- **Paginated results** — browse large libraries comfortably; the all-files view loads 20 tiles at a time with a "Show more" button
- **Double-click to open** — open any result directly in your system's default application

---

## 🖥️ Demo

| Embed a folder | Search results |
|---|---|
| Select any folder → click **⚡ Embed all** → files are embedded in the background | Type a natural-language query → ranked results appear with RRF scores |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────┐
│                  main.py (GUI)               │
│  PyQt5 window · tiles · search bar · paging │
└───────────────────┬─────────────────────────┘
                    │ calls
┌───────────────────▼─────────────────────────┐
│                 logic.py                     │
│                                              │
│  ┌─────────────┐    ┌──────────────────────┐ │
│  │  CLIP Model  │    │  ChromaDB (on-disk)  │ │
│  │  ViT-B/32   │    │  images_collection   │ │
│  │  (OpenCLIP) │    │  metadata_collection │ │
│  └──────┬──────┘    └──────────┬───────────┘ │
│         │  embed               │  query      │
│  ┌──────▼──────────────────────▼───────────┐ │
│  │         Reciprocal Rank Fusion (RRF)    │ │
│  │   0.6 × content score                  │ │
│  │ + 0.4 × metadata score                 │ │
│  │ + 0.1 × overlap bonus                  │ │
│  └─────────────────────────────────────────┘ │
└─────────────────────────────────────────────┘
```

**Two embeddings are stored per file:**

| Channel | Images | Documents |
|---|---|---|
| **Content** | CLIP visual embedding | CLIP text embedding of extracted content |
| **Metadata** | EXIF data (date, GPS, resolution, size) | Filename, format, file size |

---

## 📦 Installation

### Prerequisites

- Python 3.9+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-username/clip-search.git
cd clip-search
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run

```bash
python main.py
```

The CLIP model (~330 MB) downloads automatically on first launch.

---

## 📋 Requirements

```
torch
open_clip_torch
Pillow
chromadb
pdfplumber
python-docx
PyQt5
```

> **GPU optional** — runs on CPU by default. For faster embedding on large libraries, a CUDA-capable GPU is recommended.

---

## 🚀 Usage

1. **Browse** — click *Browse folder* and select a directory (searched recursively)
2. **Embed** — click *⚡ Embed all* to index all supported files; progress is shown in real time. Already-indexed files are skipped automatically.
3. **Search** — type a natural language query and press *Search* or hit Enter
4. **Clear** — click *✕ Clear* to reset the query and return to the full file view
5. **Open** — double-click any tile to open the file in your default application

### Supported file types

| Category | Extensions |
|---|---|
| Images | `.jpg` `.jpeg` `.png` `.bmp` `.gif` `.tiff` `.webp` `.ico` `.jfif` `.ppm` `.pgm` |
| Documents | `.pdf` `.txt` `.doc` `.docx` |

---

## 🔧 Configuration

| Constant | File | Default | Description |
|---|---|---|---|
| `PAGE_SIZE` | `main.py` | `20` | Tiles shown per page in the all-files view |
| `THUMBNAIL_SIZE` | `main.py` | `160` | Tile size in pixels |
| Top K | GUI spinner | `10` | Number of search results to return (max 100) |
| ChromaDB path | `logic.py` | `./chroma_db` | Where embeddings are persisted |

---

## 🧠 How It Works

### Embedding

For each file, two embeddings are generated and stored in ChromaDB:

- **Images** — the image is passed through CLIP's vision encoder; EXIF metadata is encoded as a text string and passed through the text encoder.
- **Documents** — text is extracted (PDF via `pdfplumber`, DOCX via `python-docx`), truncated to fit CLIP's 77-token window, and encoded as text. A short metadata string (name, format, size) is encoded separately.

### Search

At query time, the text query is encoded with CLIP's text encoder and used to query both ChromaDB collections. Results are fused using a weighted Reciprocal Rank Fusion formula, producing a single ranked list that reflects both semantic content similarity and metadata relevance.

### Caching

Embeddings are stored persistently in `./chroma_db`. On subsequent runs, files that are already in both collections are skipped, making re-indexing fast even for large libraries.

---

## 📁 Project Structure

```
clip-search/
├── main.py          # PyQt5 GUI — window, tiles, search bar, pagination
├── logic.py         # Embedding logic, ChromaDB integration, RRF fusion
├── requirements.txt
├── chroma_db/       # Auto-created — persisted vector embeddings (gitignored)
└── README.md
```

> Add `chroma_db/` to your `.gitignore` — it can grow large and is regenerated automatically.

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| Vision-Language Model | [OpenCLIP](https://github.com/mlfoundations/open_clip) (ViT-B/32, OpenAI weights) |
| Vector Database | [ChromaDB](https://www.trychroma.com/) |
| GUI | [PyQt5](https://riverbankcomputing.com/software/pyqt/) |
| PDF parsing | [pdfplumber](https://github.com/jsvine/pdfplumber) |
| DOCX parsing | [python-docx](https://python-docx.readthedocs.io/) |
| Image processing | [Pillow](https://pillow.readthedocs.io/) |

---

## 📄 License

MIT License — feel free to use, modify, and distribute.