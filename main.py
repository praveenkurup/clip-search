import sys
import os
from pathlib import Path

import torch
import open_clip

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QFileDialog, QProgressBar,
    QScrollArea, QGridLayout, QSpinBox, QFrame,
    QStatusBar, QMessageBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QFont, QColor, QPalette

from logic import (
    ALL_SUPPORTED_EXTENSIONS,
    SUPPORTED_DOCUMENTS,
    SUPPORTED_EXTENSIONS,
    EmbeddingWorker,
    encode_text_query,
    fused_search,
)

THUMBNAIL_SIZE = 160
PAGE_SIZE = 20          # files shown before "Show more"

# Icon text shown in the tile for each document extension
DOC_ICONS = {
    ".pdf":  "📄 PDF",
    ".txt":  "📝 TXT",
    ".doc":  "📘 DOC",
    ".docx": "📘 DOCX",
}


# ──────────────────────────────────────────────────────────────────────────────
#  Thumbnail / document tile widget
# ──────────────────────────────────────────────────────────────────────────────

class ImageTile(QFrame):
    def __init__(self, path, score=None, parent=None):
        super().__init__(parent)
        self.path = path
        self.setFixedSize(THUMBNAIL_SIZE + 10, THUMBNAIL_SIZE + 40)
        self.setStyleSheet("""
            QFrame {
                background: #f8f8f8;
                border: 1px solid #ddd;
                border-radius: 8px;
            }
            QFrame:hover {
                border: 1.5px solid #5563DE;
                background: #f0f2ff;
            }
        """)
        self.setToolTip(path)
        self.setCursor(Qt.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        ext = Path(path).suffix.lower()
        preview_label = QLabel()
        preview_label.setAlignment(Qt.AlignCenter)
        preview_label.setFixedSize(THUMBNAIL_SIZE, THUMBNAIL_SIZE)

        if ext in SUPPORTED_DOCUMENTS:
            # Show a large file-type icon instead of a pixmap
            icon_text = DOC_ICONS.get(ext, "📄")
            preview_label.setText(icon_text)
            preview_label.setStyleSheet(
                "font-size: 36px; border: none; background: #eef0ff; border-radius: 6px;"
            )
        else:
            try:
                pix = QPixmap(path).scaled(
                    THUMBNAIL_SIZE, THUMBNAIL_SIZE,
                    Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                preview_label.setPixmap(pix)
            except Exception:
                preview_label.setText("?")

        name_label = QLabel(Path(path).name)
        name_label.setAlignment(Qt.AlignCenter)
        name_label.setStyleSheet("font-size: 10px; color: #555; border: none;")
        name_label.setWordWrap(False)
        name_label.setFixedWidth(THUMBNAIL_SIZE)
        name_label.setText(self._elide(Path(path).name, 22))

        layout.addWidget(preview_label)
        layout.addWidget(name_label)

        if score is not None:
            score_label = QLabel(f"lf: {score:.5f}")
            score_label.setAlignment(Qt.AlignCenter)
            score_label.setStyleSheet(
                "font-size: 10px; color: #5563DE; font-weight: bold; border: none;"
            )
            layout.addWidget(score_label)

    def _elide(self, text, max_chars):
        return text if len(text) <= max_chars else text[:max_chars - 1] + "…"

    def mouseDoubleClickEvent(self, event):
        if sys.platform == "win32":
            os.startfile(self.path)
        else:
            os.system(f'xdg-open "{self.path}"')


# ──────────────────────────────────────────────────────────────────────────────
#  Main window
# ──────────────────────────────────────────────────────────────────────────────

class CLIPSearchApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CLIP Image & Document Search")
        self.resize(1100, 780)

        self.model       = None
        self.preprocess  = None
        self.tokenizer   = None
        self.image_paths   = []   # all indexed file paths (images + docs)
        self.embeddings    = {}   # {path: tensor} — in-memory cache
        self.worker        = None
        self.folder        = None
        self._shown_count  = 0    # tiles currently visible in the all-files view

        self._init_ui()
        self._load_model_async()

    # ── UI BUILD ──────────────────────────────────────────────────────────────

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 8)
        root.setSpacing(12)

        # Top bar
        top = QHBoxLayout()

        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Select a folder to index images & documents…")
        self.folder_edit.setReadOnly(True)
        self.folder_edit.setMinimumWidth(400)

        browse_btn = QPushButton("Browse folder")
        browse_btn.clicked.connect(self._browse_folder)

        self.img_count_label = QLabel("No folder selected")
        self.img_count_label.setStyleSheet("color: #666; font-size: 13px;")

        self.embed_btn = QPushButton("⚡  Embed all")
        self.embed_btn.setEnabled(False)
        self.embed_btn.setStyleSheet(
            "QPushButton { background: #5563DE; color: white; border-radius: 6px;"
            "  padding: 6px 18px; font-weight: bold; }"
            "QPushButton:disabled { background: #ccc; color: #888; }"
            "QPushButton:hover { background: #4451C8; }"
        )
        self.embed_btn.clicked.connect(self._start_embedding)

        self.status_badge = QLabel()
        self.status_badge.setFixedSize(16, 16)
        self.status_badge.setStyleSheet("border-radius: 8px; background: #ccc;")
        self.status_badge.setToolTip("Embedding status")

        top.addWidget(self.folder_edit)
        top.addWidget(browse_btn)
        top.addWidget(self.img_count_label)
        top.addStretch()
        top.addWidget(self.status_badge)
        top.addWidget(self.embed_btn)
        root.addLayout(top)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(18)
        self.progress_bar.setStyleSheet(
            "QProgressBar { border: 1px solid #ddd; border-radius: 8px; background: #f0f0f0; }"
            "QProgressBar::chunk { background: #5563DE; border-radius: 8px; }"
        )
        self.progress_bar.hide()
        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet("font-size: 11px; color: #666;")
        self.progress_label.hide()
        root.addWidget(self.progress_bar)
        root.addWidget(self.progress_label)

        # Search bar
        search_row = QHBoxLayout()

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Type a text query and press Search…")
        self.search_edit.returnPressed.connect(self._do_search)
        self.search_edit.setEnabled(False)

        self.search_btn = QPushButton("Search")
        self.search_btn.setEnabled(False)
        self.search_btn.setStyleSheet(
            "QPushButton { background: #222; color: white; border-radius: 6px; padding: 6px 16px; }"
            "QPushButton:disabled { background: #ccc; color: #888; }"
            "QPushButton:hover { background: #444; }"
        )
        self.search_btn.clicked.connect(self._do_search)

        self.clear_btn = QPushButton("✕  Clear")
        self.clear_btn.setEnabled(False)
        self.clear_btn.setToolTip("Clear the query and show all embedded files")
        self.clear_btn.setStyleSheet(
            "QPushButton { background: #e8e8e8; color: #444; border-radius: 6px; padding: 6px 12px; }"
            "QPushButton:disabled { background: #f0f0f0; color: #bbb; }"
            "QPushButton:hover { background: #d0d0d0; }"
        )
        self.clear_btn.clicked.connect(self._clear_search)

        k_label = QLabel("Top K:")
        k_label.setStyleSheet("font-size: 13px; color: #444;")
        self.k_spin = QSpinBox()
        self.k_spin.setRange(1, 100)
        self.k_spin.setValue(10)
        self.k_spin.setFixedWidth(60)
        self.k_spin.setToolTip("Number of results to return")

        search_row.addWidget(self.search_edit)
        search_row.addWidget(self.search_btn)
        search_row.addWidget(self.clear_btn)
        search_row.addWidget(k_label)
        search_row.addWidget(self.k_spin)
        root.addLayout(search_row)

        # Divider
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #e0e0e0;")
        root.addWidget(line)

        # Grid / scroll area
        self.grid_label = QLabel("Files will appear here after embedding.")
        self.grid_label.setAlignment(Qt.AlignCenter)
        self.grid_label.setStyleSheet("color: #aaa; font-size: 14px; padding: 40px;")

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)

        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setSpacing(10)
        self.grid_layout.setContentsMargins(4, 4, 4, 4)
        self.grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        self.scroll.setWidget(self.grid_widget)

        root.addWidget(self.grid_label)
        root.addWidget(self.scroll, 1)

        self.statusBar().showMessage("Loading CLIP model (ViT-B-32)…")

    # ── MODEL LOADING ─────────────────────────────────────────────────────────

    def _load_model_async(self):
        """Spin up a QThread to load the CLIP model without blocking the UI."""

        class ModelLoader(QThread):
            done = pyqtSignal(object, object, object)
            err  = pyqtSignal(str)

            def run(self):
                try:
                    m, _, prep = open_clip.create_model_and_transforms(
                        "ViT-B-32", pretrained="openai"
                    )
                    m.eval()
                    tok = open_clip.get_tokenizer("ViT-B-32")
                    self.done.emit(m, prep, tok)
                except Exception as e:
                    self.err.emit(str(e))

        self._model_loader = ModelLoader()
        self._model_loader.done.connect(self._on_model_loaded)
        self._model_loader.err.connect(
            lambda e: self.statusBar().showMessage(f"Model error: {e}")
        )
        self._model_loader.start()

    def _on_model_loaded(self, model, preprocess, tokenizer):
        self.model      = model
        self.preprocess = preprocess
        self.tokenizer  = tokenizer
        self.statusBar().showMessage("Model loaded. Select a folder to begin.")

    # ── FOLDER SELECTION ──────────────────────────────────────────────────────

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        self.folder = folder
        if not folder:
            return

        self.folder_edit.setText(folder)
        self.embeddings = {}
        self._set_embedded_status(False)

        paths = []
        for root_dir, _, files in os.walk(folder):
            for f in files:
                if Path(f).suffix.lower() in ALL_SUPPORTED_EXTENSIONS:
                    paths.append(os.path.join(root_dir, f))

        self.image_paths = paths

        # Break down the count for the label
        img_count = sum(1 for p in paths if Path(p).suffix.lower() in SUPPORTED_EXTENSIONS)
        doc_count = sum(1 for p in paths if Path(p).suffix.lower() in SUPPORTED_DOCUMENTS)
        parts = []
        if img_count:
            parts.append(f"{img_count} image{'s' if img_count != 1 else ''}")
        if doc_count:
            parts.append(f"{doc_count} document{'s' if doc_count != 1 else ''}")
        count_text = ", ".join(parts) if parts else "0 files"
        self.img_count_label.setText(f"{count_text} found")

        total = len(paths)
        self.embed_btn.setEnabled(total > 0 and self.model is not None)
        self.search_edit.setEnabled(False)
        self.search_btn.setEnabled(False)

        self._clear_grid()
        self.grid_label.setText(
            f"Found {count_text}. Click 'Embed all' to index them."
            if total > 0
            else "No supported files found in the selected folder."
        )
        self.grid_label.show()
        self.statusBar().showMessage(f"Folder scanned: {count_text} found.")

    # ── EMBEDDING ─────────────────────────────────────────────────────────────

    def _start_embedding(self):
        if not self.image_paths or self.model is None:
            return

        self.embed_btn.setEnabled(False)
        self.progress_bar.setMaximum(len(self.image_paths))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.progress_label.show()
        self._clear_grid()
        self.grid_label.hide()

        self.worker = EmbeddingWorker(
            self.image_paths, self.model, self.preprocess, self.tokenizer
        )
        self.worker.progress.connect(self._on_embed_progress)
        self.worker.finished.connect(self._on_embed_done)
        self.worker.error.connect(
            lambda e: self.statusBar().showMessage(f"Error: {e}")
        )
        self.worker.start()

    def _on_embed_progress(self, done, filename):
        self.progress_bar.setValue(done)
        self.progress_label.setText(
            f"Embedding {done}/{len(self.image_paths)}: {filename}"
        )

    def _on_embed_done(self, embeddings):
        self.embeddings = embeddings
        self.progress_label.setText(f"Done! {len(embeddings)} files embedded.")
        self.progress_bar.setValue(len(self.image_paths))

        self._set_embedded_status(True)
        self.search_edit.setEnabled(True)
        self.search_btn.setEnabled(True)
        self.clear_btn.setEnabled(True)
        self.embed_btn.setEnabled(True)
        self.statusBar().showMessage(
            f"Embedding complete: {len(embeddings)} files ready to search."
        )
        self._show_all_images()

    # ── SHOW ALL FILES (paginated) ────────────────────────────────────────────

    def _show_all_images(self):
        self._clear_grid()
        self.grid_label.hide()
        self._shown_count = 0
        self._append_tiles(PAGE_SIZE)

    def _append_tiles(self, count):
        """Add the next *count* tiles starting from self._shown_count."""
        paths = self.image_paths
        total = len(paths)
        cols  = max(1, (self.scroll.width() - 20) // (THUMBNAIL_SIZE + 20))

        end = min(self._shown_count + count, total)
        for i in range(self._shown_count, end):
            # Remove the "Show more" button row before adding new tiles
            self._remove_show_more()
            tile = ImageTile(paths[i])
            row  = i // cols
            col  = i % cols
            self.grid_layout.addWidget(tile, row, col)

        self._shown_count = end

        if self._shown_count < total:
            remaining = total - self._shown_count
            self._add_show_more_button(remaining, cols)
        elif total == 0:
            self.grid_label.setText("No files embedded yet.")
            self.grid_label.show()

    def _add_show_more_button(self, remaining, cols):
        btn = QPushButton(f"Show more  ({remaining} remaining)")
        btn.setObjectName("show_more_btn")
        btn.setStyleSheet(
            "QPushButton { background: #5563DE; color: white; border-radius: 6px;"
            "  padding: 8px 24px; font-weight: bold; margin: 8px; }"
            "QPushButton:hover { background: #4451C8; }"
        )
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(lambda: self._on_show_more())
        # Place the button spanning all columns on the next row
        next_row = (self._shown_count + cols - 1) // cols
        self.grid_layout.addWidget(btn, next_row, 0, 1, cols, Qt.AlignCenter)

    def _remove_show_more(self):
        """Remove the 'Show more' button if it exists in the grid."""
        for i in range(self.grid_layout.count()):
            item = self.grid_layout.itemAt(i)
            if item and item.widget() and item.widget().objectName() == "show_more_btn":
                item.widget().deleteLater()
                self.grid_layout.takeAt(i)
                break

    def _on_show_more(self):
        self._append_tiles(PAGE_SIZE)

    # ── CLEAR SEARCH ─────────────────────────────────────────────────────────

    def _clear_search(self):
        self.search_edit.clear()
        if self.embeddings:
            self._show_all_images()
            self.statusBar().showMessage("Query cleared. Showing all embedded files.")

    # ── SEARCH ────────────────────────────────────────────────────────────────

    def _do_search(self):
        query = self.search_edit.text().strip()
        if not query:
            return
        if not self.embeddings:
            QMessageBox.information(self, "Not ready", "Please embed files first.")
            return
        if self.model is None:
            return

        k = self.k_spin.value()

        query_vec = encode_text_query(query, self.model, self.tokenizer)
        top_k     = fused_search(query_vec, self.folder, top_k=k)

        self._clear_grid()
        self.grid_label.hide()

        cols = max(1, (self.scroll.width() - 20) // (THUMBNAIL_SIZE + 20))
        for rank, (doc_id, lf_score) in enumerate(top_k):
            tile = ImageTile(doc_id, score=lf_score)
            self.grid_layout.addWidget(tile, rank // cols, rank % cols)

        self.statusBar().showMessage(
            f"Top {len(top_k)} results for \"{query}\" via lf "
            f"(content + metadata) — double-click to open"
        )

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _clear_grid(self):
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _set_embedded_status(self, ready: bool):
        color   = "#2ecc71" if ready else "#ccc"
        tooltip = "Embeddings ready" if ready else "Not embedded"
        self.status_badge.setStyleSheet(f"border-radius: 8px; background: {color};")
        self.status_badge.setToolTip(tooltip)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.embeddings and not self.search_edit.text().strip():
            self._show_all_images()


# ──────────────────────────────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    palette = app.palette()
    palette.setColor(QPalette.Window,     QColor("#ffffff"))
    palette.setColor(QPalette.WindowText, QColor("#222222"))
    app.setPalette(palette)

    app.setFont(QFont("Segoe UI", 10))

    window = CLIPSearchApp()
    window.show()
    sys.exit(app.exec_())