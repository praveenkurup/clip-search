"""
logic.py
────────
All non-GUI logic for the CLIP Image Search app:
  • ChromaDB client / collections
  • Metadata extraction helpers
  • Reciprocal Rank Fusion
  • EmbeddingWorker (QThread)

Supports:
  Images  — .jpg .jpeg .png .bmp .gif .tiff .tif .webp .ico .jfif .ppm .pgm
  Documents — .pdf .txt .doc .docx
"""

import os
import torch
import open_clip
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from pathlib import Path
import chromadb
import pdfplumber
from docx import Document

from PyQt5.QtCore import QThread, pyqtSignal


# ──────────────────────────────────────────────────────────────────────────────
#  ChromaDB setup
# ──────────────────────────────────────────────────────────────────────────────

client = chromadb.PersistentClient(path="./chroma_db")

images_collection   = client.get_or_create_collection(name="images")
metadata_collection = client.get_or_create_collection(name="metadata")

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff",
    ".tif", ".webp", ".ico", ".jfif", ".ppm", ".pgm"
}

SUPPORTED_DOCUMENTS = {".pdf", ".txt", ".doc", ".docx"}

ALL_SUPPORTED_EXTENSIONS = SUPPORTED_EXTENSIONS | SUPPORTED_DOCUMENTS


# ──────────────────────────────────────────────────────────────────────────────
#  Document text extraction
# ──────────────────────────────────────────────────────────────────────────────

def extract_text_from_file(path: str) -> str:
    """
    Extract plain text from a PDF, TXT, DOC, or DOCX file.
    Returns an empty string on failure.
    """
    ext = Path(path).suffix.lower()

    if ext == ".txt":
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception:
            return ""

    elif ext == ".pdf":
        try:
            text_parts = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            return "\n".join(text_parts)
        except Exception:
            return ""

    elif ext in (".doc", ".docx"):
        try:
            doc = Document(path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception:
            return ""

    return ""


def truncate_for_clip(text: str, max_chars: int = 2000) -> str:
    """
    CLIP's tokenizer silently truncates at 77 tokens (~300–400 chars).
    We keep up to max_chars so the most meaningful content fits.
    """
    return text[:max_chars] if len(text) > max_chars else text


# ──────────────────────────────────────────────────────────────────────────────
#  Metadata helpers
# ──────────────────────────────────────────────────────────────────────────────

def _parse_gps(gps_info: dict) -> str:
    """Convert raw GPSInfo dict to a human-readable 'lat,lon' string, or ''."""
    if not gps_info:
        return ""
    try:
        decoded = {GPSTAGS.get(k, k): v for k, v in gps_info.items()}

        def _dms_to_dd(dms, ref):
            d, m, s = dms
            dd = float(d) + float(m) / 60 + float(s) / 3600
            if ref in ("S", "W"):
                dd = -dd
            return round(dd, 6)

        lat = _dms_to_dd(decoded["GPSLatitude"],  decoded.get("GPSLatitudeRef",  "N"))
        lon = _dms_to_dd(decoded["GPSLongitude"], decoded.get("GPSLongitudeRef", "E"))
        return f"{lat},{lon}"
    except Exception:
        return ""


def build_meta_str(image_path: str) -> str:
    """
    Build a rich text description of an image's metadata.
    Used to create a separate semantic embedding for metadata-aware search.
    """
    try:
        img = Image.open(image_path)
        exif_raw = img._getexif() or {}
        exif = {TAGS.get(k, k): v for k, v in exif_raw.items()}

        gps_raw  = exif.get("GPSInfo", {})
        location = _parse_gps(gps_raw) if isinstance(gps_raw, dict) else ""

        meta_str = (
            f"resolution {img.width}x{img.height}, "
            f"taken on {exif.get('DateTimeOriginal', 'unknown date')}, "
            f"location {location}, "
            f"format {img.format or Path(image_path).suffix.lstrip('.')}, "
            f"size {os.path.getsize(image_path) // 1024}kb"
        )
    except Exception:
        meta_str = (
            f"format {Path(image_path).suffix.lstrip('.')}, "
            f"size {os.path.getsize(image_path) // 1024}kb"
        )

    return meta_str


def build_doc_meta_str(doc_path: str) -> str:
    """
    Build a short metadata description for a document file.
    Used as the 'metadata' embedding alongside the content embedding.
    """
    ext  = Path(doc_path).suffix.lstrip(".")
    size = os.path.getsize(doc_path) // 1024
    name = Path(doc_path).stem
    return f"document name {name}, format {ext}, size {size}kb"


def late_fusion(img_results, meta_results, k=60, penalty=1000):
    all_ids = set(
        [r["id"] for r in img_results] +
        [r["id"] for r in meta_results]
    )

    img_ranks  = {r["id"]: rank for rank, r in enumerate(img_results)}
    meta_ranks = {r["id"]: rank for rank, r in enumerate(meta_results)}

    def rank_score(rank):
        return 1 / (1 + rank)

    scores = {}
    for doc_id in all_ids:
        img_rank  = img_ranks.get(doc_id)
        meta_rank = meta_ranks.get(doc_id)

        img_score  = rank_score(img_rank)  if img_rank  is not None else 0.0
        meta_score = rank_score(meta_rank) if meta_rank is not None else 0.0

        overlap_bonus = (
            1 / (1 + abs(img_rank - meta_rank))
            if img_rank is not None and meta_rank is not None
            else 0.0
        )

        scores[doc_id] = (
            0.6 * img_score +
            0.4 * meta_score +
            0.1 * overlap_bonus
        )

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def path_normalization(folder: str) -> str:
    normalized = os.path.normpath(folder).replace("\\", "/")
    if not normalized.endswith("/"):
        normalized += "/"
    return normalized


# ──────────────────────────────────────────────────────────────────────────────
#  Worker thread  (embedding + ChromaDB ingestion)
# ──────────────────────────────────────────────────────────────────────────────

class EmbeddingWorker(QThread):
    """
    Background thread that embeds images/documents and their metadata into ChromaDB.

    For images   → visual embedding via encode_image()
    For documents → text content embedding via encode_text()

    Signals
    -------
    progress(int, str)  — (count_done, status_message)
    finished(dict)      — {path: tensor}  in-memory cache
    error(str)          — error message string
    """
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)

    def __init__(self, image_paths, model, preprocess, tokenizer):
        super().__init__()
        self.image_paths = image_paths
        self.model       = model
        self.preprocess  = preprocess
        self.tokenizer   = tokenizer

    def run(self):
        embeddings = {}

        for i, path in enumerate(self.image_paths):
            try:
                doc_id      = path
                folder_name = path_normalization(os.path.dirname(path))
                ext         = Path(path).suffix.lower()
                is_document = ext in SUPPORTED_DOCUMENTS

                # Skip if already stored in both collections
                in_images   = images_collection.get(ids=[doc_id], include=["embeddings", "metadatas"])
                in_metadata = metadata_collection.get(ids=[doc_id], include=["embeddings", "metadatas"])

                if in_images["ids"] and in_metadata["ids"]:
                    vec = torch.tensor(in_images["embeddings"][0])
                    embeddings[path] = vec
                    self.progress.emit(i + 1, f"[CACHED] {os.path.basename(path)}")
                    continue

                # ── Document path ─────────────────────────────────────────────
                if is_document:
                    raw_text = extract_text_from_file(path)
                    if not raw_text.strip():
                        self.progress.emit(i + 1, f"[SKIP-EMPTY] {os.path.basename(path)}")
                        continue

                    content_text = truncate_for_clip(raw_text)
                    content_tokens = self.tokenizer([content_text])
                    with torch.no_grad():
                        content_feat = self.model.encode_text(content_tokens)
                    content_feat = content_feat / content_feat.norm(dim=-1, keepdim=True)
                    content_vec  = content_feat.squeeze(0).tolist()

                    # Metadata side: doc name + format + size
                    meta_str    = build_doc_meta_str(path)
                    meta_tokens = self.tokenizer([meta_str])
                    with torch.no_grad():
                        meta_feat = self.model.encode_text(meta_tokens)
                    meta_feat = meta_feat / meta_feat.norm(dim=-1, keepdim=True)
                    meta_vec  = meta_feat.squeeze(0).tolist()

                    images_collection.upsert(
                        ids=[doc_id], embeddings=[content_vec],
                        metadatas=[{
                            "source":      path,
                            "folder_name": folder_name,
                            "file_type":   "document",
                            "ext":         ext,
                        }],
                    )
                    metadata_collection.upsert(
                        ids=[doc_id], embeddings=[meta_vec],
                        metadatas=[{
                            "source":      path,
                            "meta_str":    meta_str,
                            "folder_name": folder_name,
                            "file_type":   "document",
                            "ext":         ext,
                        }],
                    )

                    embeddings[path] = content_feat.squeeze(0)
                    self.progress.emit(i + 1, f"[DOC] {os.path.basename(path)}")

                # ── Image path ────────────────────────────────────────────────
                else:
                    img_tensor = self.preprocess(
                        Image.open(path).convert("RGB")
                    ).unsqueeze(0)

                    with torch.no_grad():
                        img_feat = self.model.encode_image(img_tensor)
                    img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                    img_vec  = img_feat.squeeze(0).tolist()

                    meta_str    = build_meta_str(path)
                    meta_tokens = self.tokenizer([meta_str])
                    with torch.no_grad():
                        meta_feat = self.model.encode_text(meta_tokens)
                    meta_feat = meta_feat / meta_feat.norm(dim=-1, keepdim=True)
                    meta_vec  = meta_feat.squeeze(0).tolist()

                    images_collection.upsert(
                        ids=[doc_id], embeddings=[img_vec],
                        metadatas=[{
                            "source":      path,
                            "folder_name": folder_name,
                            "file_type":   "image",
                        }],
                    )
                    metadata_collection.upsert(
                        ids=[doc_id], embeddings=[meta_vec],
                        metadatas=[{
                            "source":      path,
                            "meta_str":    meta_str,
                            "folder_name": folder_name,
                            "file_type":   "image",
                        }],
                    )

                    embeddings[path] = img_feat.squeeze(0)
                    self.progress.emit(i + 1, os.path.basename(path))

            except Exception as e:
                self.progress.emit(i + 1, f"[SKIP] {os.path.basename(path)}: {e}")

        self.finished.emit(embeddings)


# ──────────────────────────────────────────────────────────────────────────────
#  Model loading helper  (pure function, no GUI deps)
# ──────────────────────────────────────────────────────────────────────────────

def load_clip_model(model_name="ViT-B-32", pretrained="openai"):
    """
    Load and return (model, preprocess, tokenizer).
    Raises on failure — caller decides how to surface the error.
    """
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, preprocess, tokenizer


def encode_text_query(query: str, model, tokenizer):
    """
    Encode a text query with CLIP and return a normalised list vector.
    """
    tokens = tokenizer([query])
    with torch.no_grad():
        feat = model.encode_text(tokens)
    feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.squeeze(0).tolist()


def fused_search(query_vec, folder: str, top_k: int):
    folder_prefix = path_normalization(folder)

    img_response = images_collection.query(
        query_embeddings=[query_vec],
        n_results=images_collection.count(),
        include=["metadatas", "distances"]
    )
    meta_response = metadata_collection.query(
        query_embeddings=[query_vec],
        n_results=metadata_collection.count(),
        include=["metadatas", "distances"]
    )

    def filter_results(response):
        filtered = []
        for doc_id, meta in zip(response["ids"][0], response["metadatas"][0]):
            stored_folder = meta.get("folder_name", "")
            if stored_folder.startswith(folder_prefix):
                filtered.append({"id": doc_id})
        return filtered

    img_results  = filter_results(img_response)
    meta_results = filter_results(meta_response)

    fused = late_fusion(img_results, meta_results)
    return fused[:top_k]