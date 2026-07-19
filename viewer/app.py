"""Interactive spectrum-probe viewer (RDI-Iris-style) for phase-based motion
magnification.

Workflow: Open a clip -> Analyze (build the Riesz decomposition once) -> click a
pixel to see its temporal phase waveform and amplitude spectrum -> drag a band on
the spectrum (or type it) -> Magnify -> play the amplified result back.

Run:  python viewer/app.py [clip.mp4]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyqtgraph as pg  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from motionmag import io, gpu  # noqa: E402
from motionmag.config import MagnifyConfig  # noqa: E402
from motionmag.magnify import decompose, magnify_luma  # noqa: E402
from motionmag.probe import probe_point  # noqa: E402
from motionmag.temporal import detect_flicker, pacing_stats  # noqa: E402

pg.setConfigOption("background", "#101418")
pg.setConfigOption("foreground", "#d0d4d8")
pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)


# --------------------------------------------------------------------------- #
# Background workers
# --------------------------------------------------------------------------- #
class DecomposeWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, luma, fps, min_size, use_gpu=False):
        super().__init__()
        self.luma, self.fps, self.min_size, self.use_gpu = luma, fps, min_size, use_gpu

    def run(self):
        try:
            fn = gpu.decompose_gpu if self.use_gpu else decompose
            d = fn(self.luma, fps=self.fps, min_size=self.min_size,
                   progress=lambda a, b: self.progress.emit(a, b))
            self.done.emit(d)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(repr(e))


class LoadWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, path, **kw):
        super().__init__()
        self.path, self.kw = path, kw

    def run(self):
        try:
            clip = io.load_clip(self.path, progress=lambda a, b: self.progress.emit(a, b), **self.kw)
            self.done.emit(clip)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(repr(e))


class MagnifyWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, decomp, cfg, chroma, use_gpu=False):
        super().__init__()
        self.decomp, self.cfg, self.chroma, self.use_gpu = decomp, cfg, chroma, use_gpu

    def run(self):
        try:
            fn = gpu.magnify_luma_gpu if self.use_gpu else magnify_luma
            # Magnification is ~85% of the work; recombining chroma into display
            # frames is the rest. Report both so the bar reaches 100% only when
            # the frames are actually ready.
            luma = fn(self.decomp, self.cfg,
                      progress=lambda a, b: self.progress.emit(int(85 * a / b), 100))
            T = luma.shape[0]
            frames = np.empty((T, luma.shape[1], luma.shape[2], 3), np.uint8)
            every = max(1, T // 20)
            for t in range(T):
                yiq = np.dstack([luma[t], self.chroma[t]])
                rgb = np.clip(io.yiq_to_rgb(yiq), 0, 1)
                frames[t] = (rgb * 255 + 0.5).astype(np.uint8)
                if t % every == 0:
                    self.progress.emit(85 + int(15 * t / T), 100)
            self.progress.emit(100, 100)
            self.done.emit(frames)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(repr(e))


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("motionmag — phase-based motion magnification probe")
        self.resize(1500, 900)

        self.clip: io.Clip | None = None
        self.decomp = None
        self.orig_frames: np.ndarray | None = None
        self.mag_frames: np.ndarray | None = None
        self.probe_marker = None
        self._decomp_worker = None
        self._mag_worker = None
        self._load_worker = None
        self._loading = False
        self._busy = False              # a decompose/magnify worker is running
        self._band_user_set = False     # user has chosen a band -> don't auto-override
        self._last_probe = None         # last ProbeResult, for re-rendering the spectrum

        self._build_ui()

        self.play_timer = QtCore.QTimer(self)
        self.play_timer.timeout.connect(self._advance_frame)

    # ---- UI construction --------------------------------------------------- #
    def _build_ui(self):
        # Outer layout: top row = [ video | controls ], bottom = plots (full width).
        outer = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.setCentralWidget(outer)
        top = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        outer.addWidget(top)

        # --- left: image + playback --- #
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        self.gl = pg.GraphicsLayoutWidget()
        self.vb = self.gl.addViewBox(lockAspect=True, invertY=True)
        self.img_item = pg.ImageItem()
        self.vb.addItem(self.img_item)
        self.img_item.mouseClickEvent = self._on_image_click
        lv.addWidget(self.gl, 1)

        pc = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("▶ Play")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_play.setEnabled(False)
        self.btn_rotate = QtWidgets.QPushButton("⟳ 90°")
        self.btn_rotate.setToolTip("Rotate the loaded frames 90° (needs re-Analyze)")
        self.btn_rotate.clicked.connect(self._rotate90)
        self.btn_rotate.setEnabled(False)
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.frame_slider.valueChanged.connect(self._on_slider)
        self.frame_slider.setEnabled(False)
        self.view_combo = QtWidgets.QComboBox()
        self.view_combo.addItems(["Original", "Magnified"])
        self.view_combo.currentIndexChanged.connect(lambda _: self._show_frame(self.frame_slider.value()))
        self.frame_label = QtWidgets.QLabel("—")
        pc.addWidget(self.btn_play)
        pc.addWidget(self.btn_rotate)
        pc.addWidget(self.frame_slider, 1)
        pc.addWidget(QtWidgets.QLabel("View:"))
        pc.addWidget(self.view_combo)
        pc.addWidget(self.frame_label)
        lv.addLayout(pc)
        top.addWidget(left)

        # --- right: controls (scrollable, compact) --- #
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)

        # file / analyze controls
        gb_file = QtWidgets.QGroupBox("Clip")
        fl = QtWidgets.QGridLayout(gb_file)
        self.btn_open = QtWidgets.QPushButton("Open video…")
        self.btn_open.clicked.connect(self.open_file)
        self.lbl_info = QtWidgets.QLabel("No clip loaded.")
        self.lbl_info.setWordWrap(True)
        self.spin_fps = QtWidgets.QDoubleSpinBox()
        self.spin_fps.setRange(0.1, 100000); self.spin_fps.setDecimals(3); self.spin_fps.setValue(30)
        self.spin_downscale = QtWidgets.QSpinBox(); self.spin_downscale.setRange(1, 8); self.spin_downscale.setValue(2)
        self.spin_start = QtWidgets.QDoubleSpinBox(); self.spin_start.setRange(0, 100000); self.spin_start.setDecimals(2); self.spin_start.setSuffix(" s")
        self.spin_maxframes = QtWidgets.QSpinBox(); self.spin_maxframes.setRange(0, 100000); self.spin_maxframes.setValue(600)
        self.combo_rotate = QtWidgets.QComboBox(); self.combo_rotate.addItems(["0°", "90°", "180°", "270°"])
        self.btn_reload = QtWidgets.QPushButton("Load segment")
        self.btn_reload.clicked.connect(self._reload_clip); self.btn_reload.setEnabled(False)
        fl.addWidget(self.btn_open, 0, 0, 1, 2)
        fl.addWidget(QtWidgets.QLabel("True fps"), 1, 0); fl.addWidget(self.spin_fps, 1, 1)
        fl.addWidget(QtWidgets.QLabel("Downscale"), 2, 0); fl.addWidget(self.spin_downscale, 2, 1)
        fl.addWidget(QtWidgets.QLabel("Start"), 3, 0); fl.addWidget(self.spin_start, 3, 1)
        fl.addWidget(QtWidgets.QLabel("Frames to load (0=all)"), 4, 0); fl.addWidget(self.spin_maxframes, 4, 1)
        fl.addWidget(QtWidgets.QLabel("Rotate"), 5, 0); fl.addWidget(self.combo_rotate, 5, 1)
        fl.addWidget(self.btn_reload, 6, 0, 1, 2)
        fl.addWidget(self.lbl_info, 7, 0, 1, 2)
        rv.addWidget(gb_file)

        # analyze
        gb_an = QtWidgets.QGroupBox("Analyze")
        al = QtWidgets.QGridLayout(gb_an)
        self.spin_minsize = QtWidgets.QSpinBox(); self.spin_minsize.setRange(4, 64); self.spin_minsize.setValue(8)
        self.chk_gpu = QtWidgets.QCheckBox("Use GPU (CUDA)")
        self.chk_gpu.setChecked(gpu.is_available())
        self.chk_gpu.setEnabled(gpu.is_available())
        self.chk_gpu.setToolTip("Torch/CUDA acceleration" if gpu.is_available()
                                else "No CUDA GPU detected")
        self.btn_analyze = QtWidgets.QPushButton("Analyze (decompose)")
        self.btn_analyze.clicked.connect(self.analyze)
        self.btn_analyze.setEnabled(False)
        self.prog_analyze = QtWidgets.QProgressBar()
        al.addWidget(QtWidgets.QLabel("Min level size"), 0, 0); al.addWidget(self.spin_minsize, 0, 1)
        al.addWidget(self.chk_gpu, 1, 0, 1, 2)
        al.addWidget(self.btn_analyze, 2, 0, 1, 2)
        al.addWidget(self.prog_analyze, 3, 0, 1, 2)
        rv.addWidget(gb_an)

        # magnify controls
        gb_mag = QtWidgets.QGroupBox("Magnify")
        ml = QtWidgets.QGridLayout(gb_mag)
        self.spin_flo = QtWidgets.QDoubleSpinBox(); self.spin_flo.setRange(0.001, 100000); self.spin_flo.setDecimals(3); self.spin_flo.setValue(0.5)
        self.spin_fhi = QtWidgets.QDoubleSpinBox(); self.spin_fhi.setRange(0.002, 100000); self.spin_fhi.setDecimals(3); self.spin_fhi.setValue(3.0)
        self.spin_flo.valueChanged.connect(self._sync_region_from_spins)
        self.spin_fhi.valueChanged.connect(self._sync_region_from_spins)
        self.spin_flo.editingFinished.connect(self._mark_band_user_set)
        self.spin_fhi.editingFinished.connect(self._mark_band_user_set)
        self.spin_alpha = QtWidgets.QDoubleSpinBox(); self.spin_alpha.setRange(0, 500); self.spin_alpha.setValue(20)
        self.spin_sigma = QtWidgets.QDoubleSpinBox(); self.spin_sigma.setRange(0, 20); self.spin_sigma.setValue(2.0)
        self.combo_filter = QtWidgets.QComboBox(); self.combo_filter.addItems(["fir", "iir"])
        self.btn_magnify = QtWidgets.QPushButton("Magnify band")
        self.btn_magnify.clicked.connect(self.magnify)
        self.btn_magnify.setEnabled(False)
        self.prog_magnify = QtWidgets.QProgressBar()
        ml.addWidget(QtWidgets.QLabel("f_lo (Hz)"), 0, 0); ml.addWidget(self.spin_flo, 0, 1)
        ml.addWidget(QtWidgets.QLabel("f_hi (Hz)"), 0, 2); ml.addWidget(self.spin_fhi, 0, 3)
        ml.addWidget(QtWidgets.QLabel("α"), 1, 0); ml.addWidget(self.spin_alpha, 1, 1)
        ml.addWidget(QtWidgets.QLabel("σ blur"), 1, 2); ml.addWidget(self.spin_sigma, 1, 3)
        ml.addWidget(QtWidgets.QLabel("filter"), 2, 0); ml.addWidget(self.combo_filter, 2, 1)
        ml.addWidget(self.btn_magnify, 3, 0, 1, 4)
        ml.addWidget(self.prog_magnify, 4, 0, 1, 4)
        rv.addWidget(gb_mag)
        rv.addStretch(1)

        # Controls live in a compact, scrollable side column.
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(470)
        top.addWidget(scroll)

        # --- bottom: the two probe plots, full width, in their own splitter --- #
        plots = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        _title = {"size": "11pt", "bold": True}

        self.plt_wave = pg.PlotWidget(title="Phase waveform — click a pixel")
        self.plt_wave.setLabel("bottom", "time", "s")
        self.plt_wave.setLabel("left", "phase", "rad")
        self.plt_wave.showGrid(x=True, y=True, alpha=0.2)
        self.plt_wave.setMinimumHeight(150)
        self.curve_wave = self.plt_wave.plot(pen=pg.mkPen("#37c8ff", width=1.5))
        plots.addWidget(self.plt_wave)

        # Spectrum plot lives in a container with a small header row of options.
        spec_box = QtWidgets.QWidget()
        sv = QtWidgets.QVBoxLayout(spec_box)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(2)
        hdr = QtWidgets.QHBoxLayout()
        hdr.addWidget(QtWidgets.QLabel("Amplitude spectrum — drag the shaded band to select f_lo–f_hi"))
        hdr.addStretch(1)
        self.chk_db = QtWidgets.QCheckBox("dB")
        self.chk_db.setToolTip("Show amplitude on a decibel (20·log₁₀) scale")
        self.chk_db.toggled.connect(self._render_spectrum)
        self.chk_autoy = QtWidgets.QCheckBox("Auto Y")
        self.chk_autoy.setChecked(True)
        self.chk_autoy.setToolTip("Auto-scale the Y axis to fit the spectrum")
        self.chk_autoy.toggled.connect(self._render_spectrum)
        hdr.addWidget(self.chk_db)
        hdr.addWidget(self.chk_autoy)
        sv.addLayout(hdr)

        self.plt_spec = pg.PlotWidget()
        self.plt_spec.setLabel("bottom", "frequency", "Hz")
        self.plt_spec.setLabel("left", "amplitude")
        self.plt_spec.showGrid(x=True, y=True, alpha=0.2)
        self.plt_spec.setMinimumHeight(150)
        # Re-fit the Y axis whenever the visible frequency range changes, so
        # Auto-Y stays continuous as the user pans/zooms.
        self.plt_spec.getViewBox().sigXRangeChanged.connect(self._refit_spectrum_y)
        self.curve_spec = self.plt_spec.plot(pen=pg.mkPen("#ffd23f", width=1.5),
                                             fillLevel=0, brush=(255, 210, 63, 40))
        # dashed line marking the clicked pixel's dominant peak (visual hint only)
        self.peak_line = pg.InfiniteLine(angle=90, movable=False,
                                         pen=pg.mkPen("#ff6b6b", width=1.5, style=QtCore.Qt.DashLine))
        self.peak_line.setVisible(False)
        self.plt_spec.addItem(self.peak_line)
        self.region = pg.LinearRegionItem(values=(0.5, 3.0), brush=(80, 160, 255, 45))
        self.region.sigRegionChanged.connect(self._sync_spins_from_region)
        # A user drag/edit of the band locks it so later pixel clicks don't move it.
        self.region.sigRegionChangeFinished.connect(self._mark_band_user_set)
        self.plt_spec.addItem(self.region)
        sv.addWidget(self.plt_spec)
        plots.addWidget(spec_box)
        plots.setSizes([260, 320])
        outer.addWidget(plots)

        top.setStretchFactor(0, 1)
        top.setSizes([1100, 380])
        outer.setStretchFactor(0, 1)
        outer.setSizes([560, 380])

        self.statusBar().showMessage("Open a clip to begin.")

    # ---- clip loading ------------------------------------------------------ #
    def open_file(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open video", "", "Video (*.mp4 *.mov *.avi *.mkv *.hevc);;All (*)")
        if not path:
            return
        try:
            meta = io.probe_clip(path)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Error", f"Could not read clip:\n{e}")
            return
        # Default True fps to the recorded capture rate when present: phones
        # export slow-mo (e.g. 240 fps) on a 30 fps timeline, and the capture
        # rate is the physically correct sample rate. Falls back to timeline fps.
        self.spin_fps.setValue(meta.get("capture_fps") or meta.get("fps") or 30.0)
        self._pending_path = path
        self._meta = meta
        self.btn_reload.setEnabled(True)
        dur = meta.get("duration")
        nf = meta.get("n_frames")
        cap = meta.get("capture_fps")
        note = [f"{Path(path).name}",
                f"{meta.get('width')}×{meta.get('height')} · {nf} frames · "
                f"{meta.get('fps'):.2f} fps · {dur:.0f}s" if dur else ""]
        if cap and abs(cap - (meta.get('fps') or 0)) > 0.5:
            note.append(f"slow-mo: using capture {cap:.0f} fps (timeline is "
                        f"{meta.get('fps'):.1f}); change True fps if wrong")
        if nf and dur and dur > 20:
            note.append(f"long clip — load a segment (default {self.spin_maxframes.value()} frames).")
        self.lbl_info.setText("\n".join(x for x in note if x))
        self._reload_clip()

    def _reload_clip(self):
        if self._loading or not getattr(self, "_pending_path", None):
            return
        maxf = self.spin_maxframes.value() or None
        rot = int(self.combo_rotate.currentText().rstrip("°"))
        self._loading = True
        self._set_load_progress_mode(True)
        self.btn_open.setEnabled(False); self.btn_reload.setEnabled(False)
        self.btn_analyze.setEnabled(False); self.btn_magnify.setEnabled(False)
        self.statusBar().showMessage("Loading clip segment…")
        self._load_worker = LoadWorker(
            self._pending_path, max_frames=maxf, downscale=self.spin_downscale.value(),
            fps_override=self.spin_fps.value(), rotate=rot, start_sec=self.spin_start.value())
        self._load_worker.progress.connect(self._on_load_progress)
        self._load_worker.done.connect(self._on_clip_loaded)
        self._load_worker.failed.connect(self._on_load_failed)
        self._load_worker.start()

    def _on_load_progress(self, done, total):
        pct = int(100 * done / max(total, 1))
        self.frame_slider.setValue(int(1000 * done / max(total, 1)))
        phase = "decoding" if done < 55 else "converting color"
        self.frame_label.setText(f"{phase}… {pct}%")

    def _on_load_failed(self, msg):
        self._loading = False
        self._set_load_progress_mode(False)
        self.btn_open.setEnabled(True); self.btn_reload.setEnabled(True)
        QtWidgets.QMessageBox.critical(self, "Error", f"Load failed:\n{msg}")
        self.statusBar().showMessage("Load failed: " + msg)

    def _on_clip_loaded(self, clip):
        self._loading = False
        self._set_load_progress_mode(False)
        self.clip = clip
        self.decomp = None
        self.mag_frames = None
        self.orig_frames = clip.rgb  # kept from decode; no re-conversion
        self.view_combo.setCurrentIndex(0)
        self._band_user_set = False  # fresh clip -> first probe may suggest a band
        self.peak_line.setVisible(False)

        meta = self._meta
        cap = meta.get("capture_fps")
        info = [f"{Path(self._pending_path).name}",
                f"{clip.width}×{clip.height}  ·  {clip.n_frames} frames  ·  {clip.fps:.3f} fps"]
        if cap and abs(cap - (meta.get('fps') or 0)) > 0.5:
            info.append(f"capture-fps tag {cap:.0f}; using {clip.fps:.1f} (change True fps to override)")
        if clip.pts is not None:
            ps = pacing_stats(clip.pts)
            info.append(f"jitter {ps['jitter_frac']:.2%}, {ps['n_gaps']} gap(s)")
        mean_luma = clip.luma.reshape(clip.n_frames, -1).mean(1)
        peaks = detect_flicker(mean_luma, clip.fps)
        if peaks:
            info.append("flicker: " + ", ".join(f"{f:.1f}Hz" for f, _ in peaks[:3]))
        self.lbl_info.setText("\n".join(info))

        self.btn_open.setEnabled(True); self.btn_reload.setEnabled(True)
        self.frame_slider.setRange(0, clip.n_frames - 1)
        self.frame_slider.setValue(0)
        self.frame_slider.setEnabled(True)
        self.btn_play.setEnabled(True)
        self.btn_rotate.setEnabled(True)
        self.btn_analyze.setEnabled(True)
        self.btn_magnify.setEnabled(False)
        self._show_frame(0)
        self.vb.autoRange()
        self.statusBar().showMessage(f"Loaded {clip.n_frames} frames. Click Analyze.")

    def _rotate90(self):
        """Rotate the loaded frames 90° CCW in memory (instant, no re-decode)."""
        if self.clip is None or self._loading:
            return
        ax = (1, 2)  # rotate the (H, W) axes of the (T, ...) arrays
        self.clip.luma = np.ascontiguousarray(np.rot90(self.clip.luma, 1, axes=ax))
        self.clip.chroma = np.ascontiguousarray(np.rot90(self.clip.chroma, 1, axes=ax))
        if self.clip.rgb is not None:
            self.clip.rgb = np.ascontiguousarray(np.rot90(self.clip.rgb, 1, axes=ax))
        self.orig_frames = self.clip.rgb

        # Orientation changed -> any decomposition / magnified result is stale.
        self.decomp = None
        self.mag_frames = None
        self.btn_magnify.setEnabled(False)
        self.btn_analyze.setEnabled(True)
        self.view_combo.setCurrentIndex(0)
        if self.probe_marker is not None:
            self.probe_marker.setData([], [])
        self.curve_wave.setData([], [])
        self.curve_spec.setData([], [])

        # Keep the load-time rotate dropdown in sync so a reload matches.
        cur = int(self.combo_rotate.currentText().rstrip("°"))
        self.combo_rotate.setCurrentText(f"{(cur + 90) % 360}°")

        self._show_frame(self.frame_slider.value())
        self.vb.autoRange()
        self.statusBar().showMessage("Rotated 90°. Re-Analyze to probe/magnify this orientation.")

    def _set_load_progress_mode(self, on: bool):
        """Repurpose the bottom scrubber as a load progress bar while loading."""
        self.frame_slider.setEnabled(not on)
        self.btn_play.setEnabled(not on)
        self.btn_rotate.setEnabled(not on)
        if on:
            self.frame_slider.setRange(0, 1000)
            self.frame_slider.setValue(0)

    # ---- analyze ----------------------------------------------------------- #
    def _set_busy(self, on: bool):
        """Lock the UI while a decompose/magnify worker runs so nothing can
        reassign a running QThread out from under itself."""
        self._busy = on
        for b in (self.btn_open, self.btn_reload, self.btn_analyze,
                  self.btn_rotate, self.btn_magnify):
            b.setEnabled(not on)
        if not on:
            self.btn_magnify.setEnabled(self.decomp is not None)

    def analyze(self):
        if self.clip is None or self._busy:
            return
        self._set_busy(True)
        self.prog_analyze.setValue(0)
        self.statusBar().showMessage("Decomposing… (this is the expensive step)")
        self._decomp_worker = DecomposeWorker(self.clip.luma, self.clip.fps,
                                              self.spin_minsize.value(), use_gpu=self.chk_gpu.isChecked())
        self._decomp_worker.progress.connect(lambda a, b: self.prog_analyze.setValue(int(100 * a / b)))
        self._decomp_worker.done.connect(self._on_decomposed)
        self._decomp_worker.failed.connect(self._on_worker_failed)
        self._decomp_worker.start()

    def _on_decomposed(self, decomp):
        self.decomp = decomp
        self.mag_frames = None       # previous magnification is stale
        self._set_busy(False)
        self.statusBar().showMessage(
            f"Decomposed: {decomp.n_bands} band levels. Click a pixel, pick a band, Magnify.")

    # ---- probe ------------------------------------------------------------- #
    def _on_image_click(self, ev):
        if self.decomp is None:
            self.statusBar().showMessage("Analyze the clip before probing.")
            return
        ev.accept()
        pos = ev.pos()
        x, y = int(pos.x()), int(pos.y())
        h, w = self.decomp.level_shapes[0]
        if not (0 <= x < w and 0 <= y < h):
            return
        res = probe_point(self.decomp, x, y, radius=2, fps=self.clip.fps)
        self._last_probe = res
        self.curve_wave.setData(res.time, res.signal)
        self.plt_spec.setXRange(0, self.clip.fps / 2)
        self._render_spectrum()

        # place the pixel marker
        if self.probe_marker is None:
            self.probe_marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen("r", width=2),
                                                   brush=pg.mkBrush(255, 0, 0, 0), symbol="+")
            self.vb.addItem(self.probe_marker)
        self.probe_marker.setData([x], [y])

        # Always show this pixel's dominant peak as a hint line. Only *move the
        # band* if the user hasn't chosen one yet -- otherwise clicking a new
        # pixel would stomp a deliberate selection.
        fr, am = res.freqs, res.amplitude
        valid = fr > 0.2
        peak_txt = ""
        if np.any(valid):
            fpk = float(fr[valid][np.argmax(am[valid])])
            self.peak_line.setPos(fpk)
            self.peak_line.setVisible(True)
            peak_txt = f"  peak≈{fpk:.2f} Hz"
            if not self._band_user_set:
                bw = max(0.15 * fpk, 0.5)
                self.region.blockSignals(True)
                self.region.setRegion((max(fpk - bw, 0.01), fpk + bw))
                self.region.blockSignals(False)
                self._sync_spins_from_region()
        lock = "band locked" if self._band_user_set else "band auto-follows clicks"
        self.statusBar().showMessage(
            f"Probe ({x},{y}) level {res.level}/{self.decomp.n_bands - 1}{peak_txt}  ·  {lock}")

    def _render_spectrum(self):
        """Draw the stored probe spectrum honouring the dB and Auto-Y options."""
        res = self._last_probe
        if res is None:
            return
        freqs = res.freqs[1:]      # skip the DC bin (≈0 after detrend)
        amp = res.amplitude[1:]
        if self.chk_db.isChecked():
            y = 20.0 * np.log10(np.maximum(amp, 1e-12))
            if y.size:
                y = np.maximum(y, y.max() - 100.0)   # clamp deep nulls (100 dB floor)
            floor = float(y.min()) if y.size else -100.0
            self.plt_spec.setLabel("left", "amplitude", "dB")
            self.curve_spec.setData(freqs, y, fillLevel=floor)
        else:
            self.plt_spec.setLabel("left", "amplitude")
            self.curve_spec.setData(freqs, amp, fillLevel=0.0)
        self._refit_spectrum_y()

    def _refit_spectrum_y(self, *args):
        """Fit the spectrum Y axis to the data in the currently visible X range.

        Runs on every probe/redraw and on every X pan/zoom (via sigXRangeChanged),
        so Auto-Y is continuous. Does nothing when Auto-Y is off, leaving the
        user's manual Y zoom alone.
        """
        res = self._last_probe
        if res is None or not self.chk_autoy.isChecked():
            return
        x0, x1 = self.plt_spec.getViewBox().viewRange()[0]
        fr = res.freqs
        mask = (fr > 0) & (fr >= x0) & (fr <= x1)
        if not np.any(mask):
            return
        amp = res.amplitude[mask]
        if self.chk_db.isChecked():
            y = 20.0 * np.log10(np.maximum(amp, 1e-12))
            ymax = float(y.max())
            lo = max(float(y.min()), ymax - 100.0)   # cap dynamic range at 100 dB
            self.plt_spec.setYRange(lo - 2.0, ymax + 3.0, padding=0)
        else:
            ymax = float(amp.max())
            self.plt_spec.setYRange(0.0, ymax * 1.08 if ymax > 0 else 1e-6, padding=0)

    # ---- band <-> region syncing ------------------------------------------ #
    def _mark_band_user_set(self):
        self._band_user_set = True

    def _sync_spins_from_region(self):
        lo, hi = self.region.getRegion()
        for s, v in ((self.spin_flo, lo), (self.spin_fhi, hi)):
            s.blockSignals(True); s.setValue(max(v, s.minimum())); s.blockSignals(False)

    def _sync_region_from_spins(self):
        self.region.blockSignals(True)
        self.region.setRegion((self.spin_flo.value(), self.spin_fhi.value()))
        self.region.blockSignals(False)

    # ---- magnify ----------------------------------------------------------- #
    def magnify(self):
        if self.decomp is None or self._busy:
            return
        cfg = MagnifyConfig(f_lo=self.spin_flo.value(), f_hi=self.spin_fhi.value(),
                            fps=self.clip.fps, alpha=self.spin_alpha.value(),
                            sigma_spatial=self.spin_sigma.value(),
                            temporal_filter=self.combo_filter.currentText(),
                            min_size=self.spin_minsize.value())
        try:
            cfg.validate()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Invalid band", str(e))
            return
        self._set_busy(True)
        self.prog_magnify.setValue(0)
        self.statusBar().showMessage(
            f"Magnifying {cfg.f_lo:.2f}–{cfg.f_hi:.2f} Hz ×{cfg.alpha:g} ({cfg.temporal_filter})…")
        self._mag_worker = MagnifyWorker(self.decomp, cfg, self.clip.chroma,
                                         use_gpu=self.chk_gpu.isChecked())
        self._mag_worker.progress.connect(lambda a, b: self.prog_magnify.setValue(int(100 * a / b)))
        self._mag_worker.done.connect(self._on_magnified)
        self._mag_worker.failed.connect(self._on_worker_failed)
        self._mag_worker.start()

    def _on_magnified(self, frames):
        self.mag_frames = frames
        self._set_busy(False)
        self.view_combo.setCurrentIndex(1)
        self._show_frame(self.frame_slider.value())
        self.statusBar().showMessage("Magnified — showing Magnified view. Toggle View / press Play.")

    def _on_worker_failed(self, msg):
        self._set_busy(False)
        QtWidgets.QMessageBox.critical(self, "Worker error", msg)
        self.statusBar().showMessage("Error: " + msg)

    # ---- playback / display ------------------------------------------------ #
    def _current_frames(self):
        if self.view_combo.currentIndex() == 1 and self.mag_frames is not None:
            return self.mag_frames
        return self.orig_frames

    def _show_frame(self, i):
        frames = self._current_frames()
        if frames is None:
            return
        i = int(np.clip(i, 0, len(frames) - 1))
        self.img_item.setImage(frames[i], autoLevels=False, levels=(0, 255))
        self.frame_label.setText(f"{i+1}/{len(frames)}")

    def _on_slider(self, i):
        if self._loading:
            return  # slider is acting as a load progress bar
        self._show_frame(i)

    def _toggle_play(self):
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.btn_play.setText("▶ Play")
        else:
            fps = self.clip.fps if self.clip else 30
            self.play_timer.start(int(1000 / max(min(fps, 60), 1)))
            self.btn_play.setText("⏸ Pause")

    def _advance_frame(self):
        frames = self._current_frames()
        if frames is None:
            return
        nxt = (self.frame_slider.value() + 1) % len(frames)
        self.frame_slider.setValue(nxt)


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        QtCore.QTimer.singleShot(100, lambda: win.open_file(sys.argv[1]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
