"""
gui.py  --  Shape Tracer main application.
Run with:  python gui.py

Mouse controls on the image canvas
-----------------------------------
Left-click drag      pan  (works in all modes)
Short left-click     place marker  (only in 'place markers' mode)
Scroll wheel         zoom in / out centred on cursor
Middle-button drag   pan  (alternative)
Double-click         reset zoom / pan
"""

import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

# Optional drag-and-drop support.  Falls back to a plain Tk window if
# tkinterdnd2 is not installed (install with: pip install tkinterdnd2).
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _DND_BASE = TkinterDnD.Tk
    _HAS_DND  = True
except Exception:
    _DND_BASE = tk.Tk
    _HAS_DND  = False

from calibration import apply_transform, compute_transform
from detection import (
    build_diagnostic_image,
    detect_frame_boundaries,
    detect_markers,
    diagnose_markers,
    find_all_holes,
    refine_marker_position,
)
from export import export_stl, export_svg
from lens import apply_lens_correction, estimate_k1
from tracing import (
    guess_object_regions,
    labels_to_mask,
    mask_to_contour,
    region_overlay,
    segment_regions,
    trace_object,
)
from sam_backend import SamBackend


CLICK_MAX_TIME = 0.25   # seconds  – anything longer is treated as a drag
CLICK_MAX_MOVE = 8      # pixels   – total travel allowed for a short click


class App(_DND_BASE):
    PANEL_W = 275
    BG_CANVAS = "#1a1a1a"
    MARKER_COLOURS = [
        (0,   80,  255),
        (0,  200,  255),
        (0,  220,    0),
        (255, 80,    0),
    ]
    MARKER_LABELS = ["TL", "TR", "BR", "BL"]

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------

    def __init__(self):
        super().__init__()
        self.title("Shape Tracer")
        self.geometry("1320x840")
        self.minsize(900, 600)

        # processing state
        self.orig_image:    Optional[np.ndarray] = None   # as loaded from disk
        self._lens_img:     Optional[np.ndarray] = None   # after lens correction (uncropped)
        self._working_img:  Optional[np.ndarray] = None   # lens + crop applied
        self._crop_rect:    Optional[Tuple[int, int, int, int]] = None  # in lens-img px
        self.warped_image:  Optional[np.ndarray] = None
        self.display_image: Optional[np.ndarray] = None
        self.marker_pts:    Optional[np.ndarray] = None
        self.H:             Optional[np.ndarray] = None
        self.out_size:      Optional[Tuple[int, int]] = None
        self.scale_px_per_mm: float = 5.0
        self.inner_roi:     Optional[Tuple[int, int, int, int]] = None
        self.outer_roi:     Optional[Tuple[int, int, int, int]] = None
        self.contour:       Optional[np.ndarray] = None

        # zoom / pan
        self._zoom:       float = 1.0
        self._view_cx:    Optional[float] = None
        self._view_cy:    Optional[float] = None
        self._base_scale: float = 1.0
        self._disp_scale: float = 1.0
        self._disp_off:   Tuple[float, float] = (0.0, 0.0)
        self._tk_img      = None

        # click-vs-drag detection (left button)
        self._press_pos:      Optional[Tuple[int, int]] = None
        self._press_time:     float = 0.0
        self._last_drag_pos:  Optional[Tuple[int, int]] = None
        self._is_dragging:    bool = False

        # boundary rubber-band
        self._drag_start:   Optional[Tuple[int, int]] = None
        self._drag_rect_id  = None

        # pending manual markers
        self._mode: str = "idle"
        self._pending_markers: List[Tuple[float, float]] = []

        # hole-selection mode
        self._found_holes: List[Tuple[float, float, float]] = []
        self._selected_holes: List[int] = []   # indices into _found_holes

        # object selection (region segmentation) state
        self._labels:    Optional[np.ndarray] = None   # int32 region labels
        self._n_labels:  int = 0
        self._included:  set = set()                   # included region labels
        self._reseg_job  = None

        # SAM (AI) selection state
        self._sam = SamBackend()
        self._sam_loaded = False
        self._sam_points: List[List[float]] = []       # [[x,y],...]
        self._sam_labels: List[int] = []               # 1 include / 0 exclude
        self._sam_mask:   Optional[np.ndarray] = None

        # debounce jobs
        self._retrace_job    = None
        self._lens_job       = None

        # collapsible panel sections
        self._sections: dict = {}

        self._build_ui()
        self._apply_theme()
        self._refresh_controls()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        menubar   = tk.Menu(self)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open image...", accelerator="Ctrl+O",
                              command=self._open_image)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.destroy)
        menubar.add_cascade(label="File", menu=file_menu)
        test_menu = tk.Menu(menubar, tearoff=0)
        test_menu.add_command(label="Test frame detection...",
                              command=self._open_test_dialog)
        menubar.add_cascade(label="Test", menu=test_menu)

        view_menu = tk.Menu(menubar, tearoff=0)
        self.var_dark = tk.BooleanVar(value=True)
        view_menu.add_checkbutton(label="Dark mode",
                                  variable=self.var_dark,
                                  command=self._apply_theme)
        menubar.add_cascade(label="View", menu=view_menu)

        self.config(menu=menubar)
        self.bind("<Control-o>", lambda _e: self._open_image())

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # Scrollable control panel: a Canvas holds an inner Frame, with a
        # scrollbar that only appears when the content overflows.
        panel_outer = ttk.Frame(self, width=self.PANEL_W + 16)
        panel_outer.grid(row=0, column=0, sticky="nsew")
        panel_outer.grid_propagate(False)
        panel_outer.rowconfigure(0, weight=1)
        panel_outer.columnconfigure(0, weight=1)

        self._panel_canvas = tk.Canvas(
            panel_outer, width=self.PANEL_W, highlightthickness=0,
            borderwidth=0)
        self._panel_canvas.grid(row=0, column=0, sticky="nsew")

        self._panel_scroll = ttk.Scrollbar(
            panel_outer, orient="vertical", command=self._panel_canvas.yview)
        self._panel_canvas.configure(yscrollcommand=self._on_panel_scroll_set)

        panel = ttk.Frame(self._panel_canvas, padding=(8, 6))
        self._panel_window = self._panel_canvas.create_window(
            (0, 0), window=panel, anchor="nw", width=self.PANEL_W)

        # Keep the scrollregion in sync with the inner frame's size.
        panel.bind(
            "<Configure>",
            lambda _e: self._panel_canvas.configure(
                scrollregion=self._panel_canvas.bbox("all")))

        # Mousewheel scrolls the panel when the pointer is over it.
        self._panel_canvas.bind("<Enter>", self._bind_panel_wheel)
        self._panel_canvas.bind("<Leave>", self._unbind_panel_wheel)
        panel.bind("<Enter>", self._bind_panel_wheel)
        panel.bind("<Leave>", self._unbind_panel_wheel)

        self._build_panel(panel)

        cf = ttk.Frame(self)
        cf.grid(row=0, column=1, sticky="nsew")
        cf.rowconfigure(0, weight=1)
        cf.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(cf, bg=self.BG_CANVAS, cursor="crosshair",
                                highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        # left button: unified press / motion / release (handles both click and drag)
        self.canvas.bind("<Button-1>",        self._on_press)
        self.canvas.bind("<B1-Motion>",       self._on_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>",        self._on_right_click)
        self.canvas.bind("<Double-Button-1>", lambda _e: self._reset_view())
        self.canvas.bind("<Configure>",       lambda _e: self._redraw())

        # zoom
        self.canvas.bind("<MouseWheel>",      self._on_mousewheel)
        self.canvas.bind("<Button-4>",        self._on_mousewheel)
        self.canvas.bind("<Button-5>",        self._on_mousewheel)

        # middle-button pan (alternative to left-drag)
        self.canvas.bind("<Button-2>",        self._on_pan_start)
        self.canvas.bind("<B2-Motion>",       self._on_pan_drag)

        self.status_var = tk.StringVar(
            value=("Open an image to begin." if not _HAS_DND
                   else "Open an image or drag one onto the window to begin."))
        ttk.Label(self, textvariable=self.status_var, anchor="w",
                  relief="sunken", padding=(6, 2)).grid(
            row=1, column=0, columnspan=2, sticky="ew")

        # Register the whole window and the canvas as drop targets.
        if _HAS_DND:
            try:
                self.drop_target_register(DND_FILES)
                self.dnd_bind("<<Drop>>", self._on_drop)
                self.canvas.drop_target_register(DND_FILES)
                self.canvas.dnd_bind("<<Drop>>", self._on_drop)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Theming (dark / light)
    # ------------------------------------------------------------------

    # Palettes: (window bg, surface bg, text, subtle text, entry bg,
    #            accent, canvas bg)
    THEMES = {
        "dark": {
            "bg":      "#1e1e1e",
            "surface": "#2a2a2a",
            "text":    "#e6e6e6",
            "subtle":  "#9a9a9a",
            "entry":   "#333333",
            "accent":  "#4a9eff",
            "canvas":  "#141414",
            "report":  "#242424",
        },
        "light": {
            "bg":      "#f0f0f0",
            "surface": "#f7f7f7",
            "text":    "#1a1a1a",
            "subtle":  "#666666",
            "entry":   "#ffffff",
            "accent":  "#0a6cff",
            "canvas":  "#1a1a1a",
            "report":  "#f4f4f4",
        },
    }

    def _apply_theme(self) -> None:
        dark = bool(self.var_dark.get()) if hasattr(self, "var_dark") else True
        t = self.THEMES["dark" if dark else "light"]

        style = ttk.Style(self)
        # 'clam' honours custom colours on all platforms.
        try:
            style.theme_use("clam")
        except Exception:
            pass

        self.configure(bg=t["bg"])

        style.configure(".",
                        background=t["bg"], foreground=t["text"],
                        fieldbackground=t["entry"], bordercolor=t["surface"],
                        lightcolor=t["surface"], darkcolor=t["surface"])
        style.configure("TFrame", background=t["bg"])
        style.configure("TLabel", background=t["bg"], foreground=t["text"])
        style.configure("TLabelframe", background=t["bg"], foreground=t["text"],
                        bordercolor=t["subtle"])
        style.configure("TLabelframe.Label", background=t["bg"],
                        foreground=t["text"])
        style.configure("TButton", background=t["surface"], foreground=t["text"])
        style.configure("Section.TButton", background=t["surface"],
                        foreground=t["text"], font=("", 9, "bold"),
                        anchor="w", padding=(6, 4))
        style.map("Section.TButton",
                  background=[("active", t["accent"])])
        style.map("TButton",
                  background=[("active", t["accent"]), ("disabled", t["bg"])],
                  foreground=[("disabled", t["subtle"])])
        style.configure("TCheckbutton", background=t["bg"], foreground=t["text"])
        style.map("TCheckbutton", background=[("active", t["bg"])])
        style.configure("TEntry", fieldbackground=t["entry"],
                        foreground=t["text"], insertcolor=t["text"])
        style.configure("TScale", background=t["bg"])
        style.configure("Horizontal.TScale", background=t["bg"],
                        troughcolor=t["surface"])
        style.configure("TScrollbar", background=t["surface"],
                        troughcolor=t["bg"])

        # tk (non-ttk) widgets need direct colour configuration.
        if hasattr(self, "_panel_canvas"):
            self._panel_canvas.configure(bg=t["bg"])
        if hasattr(self, "canvas"):
            self.canvas.configure(bg=t["canvas"])
        # Keep the image work-area dark in both themes (best for viewing photos)
        self.BG_CANVAS = t["canvas"]

        # Re-tint any labels that used hard-coded subtle colours.
        self._theme = t
        # Refresh the current image so canvas bg shows through correctly.
        if getattr(self, "display_image", None) is not None:
            self._redraw()

    # ------------------------------------------------------------------
    # Scrollable panel helpers
    # ------------------------------------------------------------------

    def _on_panel_scroll_set(self, lo: str, hi: str) -> None:
        """Show the panel scrollbar only when content overflows."""
        if float(lo) <= 0.0 and float(hi) >= 1.0:
            self._panel_scroll.grid_remove()
        else:
            self._panel_scroll.grid(row=0, column=1, sticky="ns")
        self._panel_scroll.set(lo, hi)

    def _bind_panel_wheel(self, _e=None) -> None:
        self._panel_canvas.bind_all("<MouseWheel>", self._on_panel_wheel)
        self._panel_canvas.bind_all("<Button-4>",   self._on_panel_wheel)
        self._panel_canvas.bind_all("<Button-5>",   self._on_panel_wheel)

    def _unbind_panel_wheel(self, _e=None) -> None:
        self._panel_canvas.unbind_all("<MouseWheel>")
        self._panel_canvas.unbind_all("<Button-4>")
        self._panel_canvas.unbind_all("<Button-5>")

    def _on_panel_wheel(self, event: tk.Event) -> None:
        # Only scroll if there is overflow.
        first, last = self._panel_canvas.yview()
        if first <= 0.0 and last >= 1.0:
            return
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            self._panel_canvas.yview_scroll(-1, "units")
        else:
            self._panel_canvas.yview_scroll(1, "units")

    def _on_drop(self, event) -> None:
        """Handle a file dropped onto the window."""
        path = self._parse_drop_path(event.data)
        if path:
            self._load_image_from_path(path)

    @staticmethod
    def _parse_drop_path(data: str) -> Optional[str]:
        """
        Parse the platform-specific drop payload into a single file path.

        tkdnd wraps paths containing spaces in {curly braces} and may pass
        several space-separated paths; we take the first.
        """
        data = data.strip()
        if not data:
            return None
        if data.startswith("{"):
            end = data.find("}")
            if end != -1:
                return data[1:end]
        # No braces: first whitespace-separated token.
        return data.split()[0]

    def _make_section(self, parent: ttk.Frame, step: int, title: str) -> ttk.Frame:
        """
        Create a collapsible panel section and return its body frame.

        The section has a clickable header (which toggles collapse, and when
        collapsed shows a tick), and a body frame that existing controls pack
        into.  Sections are tracked in self._sections for auto-collapse.
        """
        wrapper = ttk.Frame(parent)
        wrapper.pack(fill="x", pady=(0, 5))

        header = ttk.Button(
            wrapper, text=f"{step}  {title}",
            style="Section.TButton",
            command=lambda s=step: self._toggle_section(s))
        header.pack(fill="x")

        body = ttk.LabelFrame(wrapper, padding=6)
        body.pack(fill="x")

        self._sections[step] = {
            "wrapper": wrapper,
            "header":  header,
            "body":    body,
            "title":   title,
            "done":    False,
            "collapsed": False,
        }
        return body

    def _toggle_section(self, step: int) -> None:
        sec = self._sections.get(step)
        if not sec:
            return
        if sec["collapsed"]:
            self._expand_section(step)
        else:
            # Only allow manual collapse of completed steps.
            if sec["done"]:
                self._collapse_section(step)

    def _collapse_section(self, step: int) -> None:
        sec = self._sections[step]
        sec["body"].pack_forget()
        sec["collapsed"] = True
        tick = "\u2713 " if sec["done"] else ""
        sec["header"].config(text=f"{tick}{step}  {sec['title']}   (click to edit)")
        self._refresh_panel_scroll()

    def _expand_section(self, step: int) -> None:
        sec = self._sections[step]
        # Re-pack the body right after its header inside the wrapper.
        sec["body"].pack(fill="x")
        sec["collapsed"] = False
        tick = "\u2713 " if sec["done"] else ""
        sec["header"].config(text=f"{tick}{step}  {sec['title']}")
        self._refresh_panel_scroll()

    def _refresh_panel_scroll(self) -> None:
        """Recompute the scrollable panel's scrollregion after a layout change."""
        try:
            self._panel_canvas.update_idletasks()
            self._panel_canvas.configure(
                scrollregion=self._panel_canvas.bbox("all"))
        except Exception:
            pass

    def _set_step_done(self, step: int, done: bool = True) -> None:
        """Mark a step complete and collapse it; expand later steps."""
        if step in self._sections:
            self._sections[step]["done"] = done

    def _advance_to_step(self, step: int) -> None:
        """
        Collapse all completed steps before *step*, expand *step* and beyond.
        Called when the workflow moves forward.
        """
        for s, sec in self._sections.items():
            if s < step:
                sec["done"] = True
                self._collapse_section(s)
            else:
                self._expand_section(s)

    def _build_panel(self, p: ttk.Frame) -> None:
        # ---- 1: Image + lens correction -----------------------------------
        s1 = self._make_section(p, 1, "Image")

        self.btn_open = ttk.Button(s1, text="Open image...",
                                   command=self._open_image)
        self.btn_open.pack(fill="x")
        self.lbl_img_info = ttk.Label(s1, text="No image loaded",
                                      foreground="gray", wraplength=240)
        self.lbl_img_info.pack(fill="x", pady=(2, 0))

        ttk.Separator(s1, orient="horizontal").pack(fill="x", pady=5)
        ttk.Label(s1, text="Lens correction (k1):").pack(anchor="w")

        lens_row = ttk.Frame(s1)
        lens_row.pack(fill="x")
        self.var_k1 = tk.DoubleVar(value=0.0)
        self.scale_k1 = ttk.Scale(lens_row, from_=-0.40, to=0.40,
                                   variable=self.var_k1, orient="horizontal",
                                   command=self._on_k1_change)
        self.scale_k1.pack(side="left", fill="x", expand=True)
        self.lbl_k1_val = ttk.Label(lens_row, text=" 0.000", width=7)
        self.lbl_k1_val.pack(side="left")

        self.btn_k1_auto = ttk.Button(s1, text="Auto-estimate k1",
                                      command=self._auto_estimate_k1)
        self.btn_k1_auto.pack(fill="x", pady=(2, 0))

        ttk.Separator(s1, orient="horizontal").pack(fill="x", pady=5)
        ttk.Label(s1, text="Crop (optional):").pack(anchor="w")
        crop_row = ttk.Frame(s1); crop_row.pack(fill="x", pady=(2, 0))
        self.btn_crop = ttk.Button(crop_row, text="Crop to region",
                                   command=self._start_crop)
        self.btn_crop.pack(side="left", fill="x", expand=True)
        self.btn_crop_reset = ttk.Button(crop_row, text="Reset",
                                         command=self._reset_crop)
        self.btn_crop_reset.pack(side="left", padx=(4, 0))
        self.lbl_crop = ttk.Label(s1, text="Full image",
                                  foreground="gray")
        self.lbl_crop.pack(anchor="w", pady=(2, 0))

        # ---- 2: Hole spacing -----------------------------------------------
        s2 = self._make_section(p, 2, "Hole spacing (mm)")

        self.var_square = tk.BooleanVar(value=True)
        ttk.Checkbutton(s2, text="Square frame", variable=self.var_square,
                        command=self._on_square_toggle).pack(anchor="w")

        rw = ttk.Frame(s2); rw.pack(fill="x", pady=(3, 0))
        ttk.Label(rw, text="Width:", width=7).pack(side="left")
        self.var_w = tk.StringVar(value="100")
        self.entry_w = ttk.Entry(rw, textvariable=self.var_w, width=8)
        self.entry_w.pack(side="left")
        ttk.Label(rw, text=" mm").pack(side="left")

        rh = ttk.Frame(s2); rh.pack(fill="x", pady=(2, 0))
        ttk.Label(rh, text="Height:", width=7).pack(side="left")
        self.var_h = tk.StringVar(value="100")
        self.entry_h = ttk.Entry(rh, textvariable=self.var_h, width=8)
        self.entry_h.pack(side="left")
        ttk.Label(rh, text=" mm").pack(side="left")

        rr = ttk.Frame(s2); rr.pack(fill="x", pady=(4, 0))
        ttk.Label(rr, text="Resolution:", width=10).pack(side="left")
        self.var_res = tk.StringVar(value="5")
        ttk.Entry(rr, textvariable=self.var_res, width=5).pack(side="left")
        ttk.Label(rr, text=" px/mm").pack(side="left")

        self._on_square_toggle()

        # ---- 3: Markers ----------------------------------------------------
        s3 = self._make_section(p, 3, "Corner markers")
        self.btn_detect_m = ttk.Button(s3, text="Auto detect",
                                       command=self._auto_detect_markers)
        self.btn_detect_m.pack(fill="x")
        self.btn_find_holes = ttk.Button(s3, text="Find all holes  (pick 4)",
                                         command=self._find_all_holes)
        self.btn_find_holes.pack(fill="x", pady=2)
        self.btn_place_m = ttk.Button(s3, text="Place manually  (short clicks)",
                                      command=self._start_manual_markers)
        self.btn_place_m.pack(fill="x")
        self.lbl_markers = ttk.Label(s3, text="Not detected",
                                     foreground="gray", wraplength=240)
        self.lbl_markers.pack(anchor="w")

        # ---- 4: Perspective ------------------------------------------------
        s4 = self._make_section(p, 4, "Perspective")
        self.btn_correct = ttk.Button(s4, text="Correct perspective",
                                      command=self._correct_perspective)
        self.btn_correct.pack(fill="x")

        # ---- 5: Boundaries -------------------------------------------------
        s5 = self._make_section(p, 5, "Frame boundary")
        self.btn_detect_b = ttk.Button(s5, text="Auto detect",
                                       command=self._auto_detect_boundary)
        self.btn_detect_b.pack(fill="x")
        self.btn_draw_b = ttk.Button(s5, text="Draw inner manually",
                                     command=self._start_manual_boundary)
        self.btn_draw_b.pack(fill="x", pady=2)
        self.btn_fit = ttk.Button(s5, text="Fit view to frame",
                                  command=self._fit_to_frame)
        self.btn_fit.pack(fill="x")
        self.lbl_boundary = ttk.Label(s5, text="Not set",
                                      foreground="gray", wraplength=240)
        self.lbl_boundary.pack(anchor="w", pady=(2, 0))

        # ---- 6: Select object ----------------------------------------------
        s6 = self._make_section(p, 6, "Select object")

        # Method selector: AI (SAM) if available, else regions.
        meth_row = ttk.Frame(s6); meth_row.pack(fill="x", pady=(0, 4))
        ttk.Label(meth_row, text="Method:").pack(side="left")
        self.var_selmethod = tk.StringVar(value="regions")
        ttk.Radiobutton(meth_row, text="Regions", value="regions",
                        variable=self.var_selmethod,
                        command=self._on_selmethod_change).pack(side="left", padx=(4,0))
        self.rb_sam = ttk.Radiobutton(meth_row, text="AI (SAM)", value="sam",
                                      variable=self.var_selmethod,
                                      command=self._on_selmethod_change)
        self.rb_sam.pack(side="left", padx=(4, 0))
        if not self._sam.is_available():
            self.rb_sam.config(state="disabled")

        self.lbl_selhelp = ttk.Label(
            s6,
            text=("Regions: the frame is split into coloured areas; left-click "
                  "to include, right-click to exclude."),
            wraplength=240, foreground="#999")
        self.lbl_selhelp.pack(anchor="w", pady=(0, 4))

        self.btn_select = ttk.Button(s6, text="Segment & select",
                                     command=self._start_select)
        self.btn_select.pack(fill="x")

        ttk.Label(s6, text="Region fineness:").pack(anchor="w", pady=(6, 0))
        fn_row = ttk.Frame(s6); fn_row.pack(fill="x")
        self.var_fineness = tk.IntVar(value=50)
        ttk.Scale(fn_row, from_=5, to=95, variable=self.var_fineness,
                  orient="horizontal",
                  command=self._on_fineness_change).pack(
            side="left", fill="x", expand=True)
        self.lbl_fineness_val = ttk.Label(fn_row, text="50 ", width=5)
        self.lbl_fineness_val.pack(side="left")
        self.btn_resegment = ttk.Button(s6, text="Re-segment",
                                        command=self._resegment)
        self.btn_resegment.pack(fill="x", pady=(2, 0))

        ttk.Separator(s6, orient="horizontal").pack(fill="x", pady=(8, 4))
        ttk.Label(s6, text="Outline cleanup:").pack(anchor="w")
        ttk.Label(s6, text="Apply after selection is complete.",
                  foreground="#999", wraplength=240).pack(anchor="w", pady=(0, 4))

        ttk.Label(s6, text="Edge smoothing:").pack(anchor="w")
        sm_row = ttk.Frame(s6); sm_row.pack(fill="x")
        self.var_smooth = tk.IntVar(value=3)
        ttk.Scale(sm_row, from_=0, to=15, variable=self.var_smooth,
                  orient="horizontal",
                  command=lambda _: self.lbl_smooth_val.config(
                      text=f"{self.var_smooth.get()}  ")).pack(
            side="left", fill="x", expand=True)
        self.lbl_smooth_val = ttk.Label(sm_row, text="3  ", width=5)
        self.lbl_smooth_val.pack(side="left")

        self.btn_apply_smooth = ttk.Button(s6, text="Apply smoothing",
                                           command=self._apply_smoothing)
        self.btn_apply_smooth.pack(fill="x", pady=(4, 0))

        self.var_show_overlay = tk.BooleanVar(value=True)
        ttk.Checkbutton(s6, text="Show region overlay",
                        variable=self.var_show_overlay,
                        command=self._redraw_selection).pack(anchor="w", pady=(4, 0))

        btn_row = ttk.Frame(s6); btn_row.pack(fill="x", pady=(6, 0))
        self.btn_clear_sel = ttk.Button(btn_row, text="Clear",
                                        command=self._clear_selection)
        self.btn_clear_sel.pack(side="left", fill="x", expand=True)
        self.btn_finish_sel = ttk.Button(btn_row, text="Finish",
                                         command=self._finish_selection)
        self.btn_finish_sel.pack(side="left", padx=(4, 0), fill="x", expand=True)

        self.lbl_trace = ttk.Label(s6, text="No selection", foreground="gray")
        self.lbl_trace.pack(anchor="w", pady=(2, 0))

        # ---- 7: Export -----------------------------------------------------
        s7 = self._make_section(p, 7, "Export")
        rt = ttk.Frame(s7); rt.pack(fill="x", pady=(0, 4))
        ttk.Label(rt, text="STL thickness:").pack(side="left")
        self.var_thick = tk.StringVar(value="3")
        ttk.Entry(rt, textvariable=self.var_thick, width=5).pack(side="left", padx=4)
        ttk.Label(rt, text="mm").pack(side="left")
        self.btn_svg = ttk.Button(s7, text="Export SVG", command=self._export_svg)
        self.btn_svg.pack(fill="x", pady=1)
        self.btn_stl = ttk.Button(s7, text="Export STL", command=self._export_stl)
        self.btn_stl.pack(fill="x")

    # ------------------------------------------------------------------
    # Control state
    # ------------------------------------------------------------------

    def _refresh_controls(self) -> None:
        has_img      = self.orig_image   is not None
        has_markers  = self.marker_pts   is not None
        has_warped   = self.warped_image is not None
        has_boundary = self.inner_roi    is not None
        has_contour  = self.contour      is not None
        has_frame    = has_warped and (has_boundary or self.outer_roi is not None)

        def st(btn, ok):
            btn.config(state="normal" if ok else "disabled")

        st(self.btn_k1_auto,  has_img)
        st(self.btn_crop,        has_img)
        st(self.btn_crop_reset,  self._crop_rect is not None)
        st(self.btn_detect_m, has_img)
        st(self.btn_find_holes, has_img)
        st(self.btn_place_m,  has_img)
        st(self.btn_correct,  has_markers)
        st(self.btn_detect_b, has_warped)
        st(self.btn_draw_b,   has_warped)
        st(self.btn_fit,      has_frame)
        sam_mode = self.var_selmethod.get() == "sam"
        st(self.btn_select,       has_warped and has_boundary)
        st(self.btn_resegment,    has_warped and has_boundary and not sam_mode)
        st(self.btn_clear_sel,    self._has_selection())
        st(self.btn_finish_sel,   self._has_selection())
        st(self.btn_apply_smooth, self._has_selection())
        st(self.btn_svg,      has_contour)
        st(self.btn_stl,      has_contour)

    def _on_square_toggle(self) -> None:
        self.entry_h.config(state="disabled" if self.var_square.get() else "normal")

    # ------------------------------------------------------------------
    # Lens correction
    # ------------------------------------------------------------------

    def _working_image(self) -> Optional[np.ndarray]:
        """Return the image with lens correction applied (or raw if k1==0)."""
        return self._working_img

    def _recompute_working_image(self) -> None:
        if self.orig_image is None:
            return
        k1 = self.var_k1.get()
        self._lens_img = apply_lens_correction(self.orig_image, k1)
        self._apply_crop_to_working()

    def _apply_crop_to_working(self) -> None:
        """Produce _working_img from _lens_img and the current crop rect."""
        if self._lens_img is None:
            return
        if self._crop_rect is None:
            self._working_img = self._lens_img.copy()
        else:
            x, y, w, h = self._crop_rect
            ih, iw = self._lens_img.shape[:2]
            x = max(0, min(x, iw - 1)); y = max(0, min(y, ih - 1))
            w = max(1, min(w, iw - x)); h = max(1, min(h, ih - y))
            self._working_img = self._lens_img[y:y+h, x:x+w].copy()

    def _on_k1_change(self, _=None) -> None:
        self.lbl_k1_val.config(text=f" {self.var_k1.get():+.3f}")
        if self._lens_job:
            self.after_cancel(self._lens_job)
        self._lens_job = self.after(200, self._apply_k1_change)

    def _apply_k1_change(self) -> None:
        """Recompute working image; reset everything downstream."""
        self._recompute_working_image()
        # Reset all downstream state since the image changed.
        self.marker_pts   = None
        self.warped_image = None
        self.inner_roi    = None
        self.outer_roi    = None
        self.contour      = None
        self._labels      = None
        self._included    = set()
        self._found_holes    = []
        self._selected_holes = []
        if self._mode in ("select_holes", "place_markers"):
            self._mode = "idle"
        self.lbl_markers.config(text="Not detected", foreground="gray")
        self.lbl_boundary.config(text="Not set",     foreground="gray")
        self.lbl_trace.config(text="Not traced",     foreground="gray")
        if self._working_img is not None:
            self.display_image = self._working_img.copy()
            self._redraw()
        self._refresh_controls()
        self._set_status("Lens correction changed.  Re-detect markers.")

    def _auto_estimate_k1(self) -> None:
        if self._working_img is None:
            return
        # Use placed markers if available; otherwise detect them automatically
        # so estimation works straight from the base image.
        pts = self.marker_pts
        if pts is None:
            pts = detect_markers(self._working_img)
        if pts is None:
            self._set_status(
                "Couldn't find markers to estimate from.  "
                "Place them manually, then auto-estimate.")
            return
        # Estimate on the working image (lens+crop) so marker coordinates align.
        # Note: estimating k1 after a crop is approximate, since the optical
        # centre is no longer the image centre; for best results estimate k1
        # before cropping.
        k1 = estimate_k1(self._working_img, pts)
        # Combine with any existing correction rather than replacing it.
        new_k1 = float(np.clip(self.var_k1.get() + k1, -0.40, 0.40))
        self.var_k1.set(round(new_k1, 4))
        self.lbl_k1_val.config(text=f" {new_k1:+.3f}")
        self._apply_k1_change()
        self._set_status(
            f"Estimated k1 = {new_k1:+.4f}.  Best estimated before cropping.  "
            "Now detect markers.")

    # ------------------------------------------------------------------
    # Crop
    # ------------------------------------------------------------------

    def _start_crop(self) -> None:
        if self._working_img is None:
            return
        if self._crop_rect is not None:
            self._reset_crop(rebuild=True)
        self._mode = "crop"
        self._drag_start = None
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
        self.display_image = self._working_img.copy()
        self.lbl_crop.config(text="Drag to select crop", foreground="#cc8800")
        self._set_status("Drag a rectangle around the frame to crop.")
        self._refresh_controls()
        self._redraw()

    def _apply_crop(self, rect_in_working: Tuple[int, int, int, int]) -> None:
        """rect is in current working-image coords; convert to lens-img coords."""
        rx, ry, rw, rh = rect_in_working
        ox, oy = 0, 0
        if self._crop_rect is not None:
            ox, oy = self._crop_rect[0], self._crop_rect[1]
        self._crop_rect = (rx + ox, ry + oy, rw, rh)
        self._apply_crop_to_working()

        self.marker_pts   = None
        self.warped_image = None
        self.inner_roi    = None
        self.outer_roi    = None
        self.contour      = None
        self._labels      = None
        self._included    = set()
        self._found_holes    = []
        self._selected_holes = []
        self._mode           = "idle"
        self.lbl_markers.config(text="Not detected", foreground="gray")
        self.lbl_boundary.config(text="Not set",     foreground="gray")
        self.lbl_trace.config(text="Not traced",     foreground="gray")

        cw, ch = self._crop_rect[2], self._crop_rect[3]
        self.lbl_crop.config(text=f"Cropped to {cw} x {ch} px", foreground="green")
        self.display_image = self._working_img.copy()
        self._reset_view()
        self._set_status("Cropped.  Now detect markers on the cropped image.")
        self._refresh_controls()

    def _reset_crop(self, rebuild: bool = False) -> None:
        if self._crop_rect is None and not rebuild:
            return
        self._crop_rect = None
        self._apply_crop_to_working()
        if not rebuild:
            self.marker_pts   = None
            self.warped_image = None
            self.inner_roi    = None
            self.outer_roi    = None
            self.contour      = None
            self._labels      = None
            self._included    = set()
            self._found_holes    = []
            self._selected_holes = []
            self._mode           = "idle"
            self.lbl_markers.config(text="Not detected", foreground="gray")
            self.lbl_boundary.config(text="Not set",     foreground="gray")
            self.lbl_trace.config(text="Not traced",     foreground="gray")
        self.lbl_crop.config(text="Full image", foreground="gray")
        if self._working_img is not None:
            self.display_image = self._working_img.copy()
        self._reset_view()
        if not rebuild:
            self._set_status("Crop reset to full image.")
        self._refresh_controls()

    # ------------------------------------------------------------------
    # Workflow steps
    # ------------------------------------------------------------------

    def _open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Open image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("All files", "*.*")])
        if not path:
            return
        self._load_image_from_path(path)

    def _load_image_from_path(self, path: str) -> None:
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror(
                "Error",
                f"Could not read the image file:\n{os.path.basename(path)}")
            return
        self.orig_image   = img
        self._lens_img    = img.copy()
        self._working_img = img.copy()
        self._crop_rect   = None
        self.warped_image = None
        self.marker_pts   = None
        self.inner_roi    = None
        self.outer_roi    = None
        self.contour      = None
        self._labels      = None
        self._included    = set()
        self._found_holes    = []
        self._selected_holes = []
        self._mode           = "idle"
        # Reset k1 for new image
        self.var_k1.set(0.0)
        self.lbl_k1_val.config(text=" 0.000")
        self.lbl_crop.config(text="Full image", foreground="gray")
        self.display_image = img.copy()
        h, w = img.shape[:2]
        self.lbl_img_info.config(
            text=f"{os.path.basename(path)}\n{w} x {h} px", foreground="black")
        self._reset_view()
        # Expand all steps for a fresh start.
        for s in self._sections:
            self._sections[s]["done"] = False
            self._expand_section(s)
        self._set_status(f"Loaded  {os.path.basename(path)}")
        self._refresh_controls()
        self._collapse_section(1)

    # ------------------------------------------------------------------

    def _auto_detect_markers(self) -> None:
        img = self._working_img
        if img is None:
            return
        pts = detect_markers(img)
        if pts is None:
            self.lbl_markers.config(
                text="Auto detect failed.  Place manually.", foreground="red")
            self._set_status("Marker detection failed.  Place manually.")
            return
        self._set_markers(pts)
        # Chain straight through: correct perspective, detect boundaries, fit.
        # Only proceed if the hole-spacing inputs are valid; otherwise leave the
        # markers set and let the user fix the dimensions and press Correct.
        if self._dimensions_valid():
            self._correct_perspective()
        else:
            self._set_status(
                "Markers detected.  Enter hole spacing (mm), then Correct perspective.")

    def _dimensions_valid(self) -> bool:
        try:
            sw = float(self.var_w.get())
            sh = sw if self.var_square.get() else float(self.var_h.get())
            sc = float(self.var_res.get())
        except ValueError:
            return False
        return sw > 0 and sh > 0 and sc > 0

    def _start_manual_markers(self) -> None:
        if self._working_img is None:
            return
        self._mode = "place_markers"
        self._pending_markers = []
        self.marker_pts   = None
        self.warped_image = None
        self.inner_roi    = None
        self.outer_roi    = None
        self.contour      = None
        self._labels      = None
        self._included    = set()
        self.display_image = self._working_img.copy()
        self.lbl_markers.config(
            text="Short-click TL, TR, BR, BL", foreground="#cc8800")
        self._set_status(
            "Short-click each hole: top-left, top-right, bottom-right, bottom-left."
            "  Drag to pan.")
        self._refresh_controls()
        self._redraw()

    def _find_all_holes(self) -> None:
        if self._working_img is None:
            return
        holes = find_all_holes(self._working_img)
        if len(holes) < 4:
            messagebox.showinfo(
                "Find holes",
                f"Only {len(holes)} candidate holes were found.\n"
                "Try adjusting lens correction or place markers manually.")
            return
        self._found_holes    = holes
        self._selected_holes = []
        self._mode           = "select_holes"
        self.marker_pts   = None
        self.warped_image = None
        self.inner_roi    = None
        self.outer_roi    = None
        self.contour      = None
        self._labels      = None
        self._included    = set()
        self.lbl_markers.config(
            text=f"{len(holes)} holes found.  Click the 4 corners.",
            foreground="#cc8800")
        self._set_status(
            "Click the 4 corner holes (any order).  "
            "Click a selected hole again to deselect.  Drag to pan.")
        self._refresh_controls()
        self._show_found_holes_overlay()

    def _toggle_hole(self, ix: float, iy: float) -> None:
        best_i, best_d = -1, float("inf")
        for i, (hx, hy, hr) in enumerate(self._found_holes):
            d = ((hx - ix) ** 2 + (hy - iy) ** 2) ** 0.5
            if d < best_d:
                best_d, best_i = d, i
        if best_i < 0:
            return
        hr = self._found_holes[best_i][2]
        if best_d > max(40, hr * 3):
            return

        if best_i in self._selected_holes:
            self._selected_holes.remove(best_i)
        elif len(self._selected_holes) < 4:
            self._selected_holes.append(best_i)

        n = len(self._selected_holes)
        if n == 4:
            pts = np.array(
                [[self._found_holes[i][0], self._found_holes[i][1]]
                 for i in self._selected_holes],
                dtype=np.float32,
            )
            from detection import _order_points
            ordered = _order_points(pts)
            self._mode = "idle"
            self._set_markers(ordered)
        else:
            self.lbl_markers.config(
                text=f"Selected {n}/4 holes", foreground="#cc8800")
            self._set_status(f"Selected {n}/4.  Click {4-n} more corner hole(s).")
            self._show_found_holes_overlay()

    def _place_marker(self, ix: float, iy: float) -> None:
        raw     = (ix, iy)
        refined = refine_marker_position(self._working_img, raw)
        moved   = ((refined[0]-raw[0])**2 + (refined[1]-raw[1])**2)**0.5
        snap    = f"  (snapped {moved:.0f} px)" if moved > 2 else ""

        self._pending_markers.append(refined)
        n   = len(self._pending_markers)
        lbl = self.MARKER_LABELS[n - 1]

        if n < 4:
            nxt = self.MARKER_LABELS[n]
            self.lbl_markers.config(
                text=f"Placed {n}/4  next: {nxt}{snap}", foreground="#cc8800")
            self._set_status(f"Placed {lbl}{snap}.  Short-click {nxt}.")
            self._show_pending_markers_overlay()
        else:
            self._mode = "idle"
            self._set_markers(np.array(self._pending_markers, dtype=np.float32))

    def _set_markers(self, pts: np.ndarray) -> None:
        self.marker_pts   = pts
        self.warped_image = None
        self.inner_roi    = None
        self.outer_roi    = None
        self.contour      = None
        self._labels      = None
        self._included    = set()
        self.lbl_markers.config(text="4 markers ready", foreground="green")
        self._set_status("Markers set.  Correct perspective.")
        self._refresh_controls()
        self._show_markers_overlay()
        self._collapse_section(2)
        self._collapse_section(3)

    # ------------------------------------------------------------------

    def _correct_perspective(self) -> None:
        if self.marker_pts is None or self._working_img is None:
            return
        try:
            sw = float(self.var_w.get())
            sh = sw if self.var_square.get() else float(self.var_h.get())
            sc = float(self.var_res.get())
        except ValueError:
            messagebox.showerror("Input error", "Invalid number.")
            return
        if sw <= 0 or sh <= 0 or sc <= 0:
            messagebox.showerror("Input error", "All values must be positive.")
            return
        self.scale_px_per_mm = sc
        self.H, _, _, self.out_size = compute_transform(
            self.marker_pts, sw, sh, sc)
        self.warped_image  = apply_transform(self._working_img, self.H, self.out_size)
        self.display_image = self.warped_image.copy()
        self.inner_roi     = None
        self.outer_roi     = None
        self.contour       = None
        self._labels      = None
        self._included    = set()
        self._reset_view()
        self._refresh_controls()
        self._redraw()
        # Automatically find the frame boundaries and fit the view.
        self._auto_detect_boundary()
        if self.inner_roi is not None:
            self._set_status(
                "Perspective corrected and frame boundary detected.  Ready to trace.")
            self._collapse_section(4)
        else:
            self._set_status(
                "Perspective corrected.  Boundary auto-detect failed - detect or draw it.")

    # ------------------------------------------------------------------

    def _auto_detect_boundary(self) -> None:
        if self.warped_image is None:
            return
        inner, outer = detect_frame_boundaries(self.warped_image)
        if inner is None and outer is None:
            self.lbl_boundary.config(
                text="Auto detect failed.  Draw manually.", foreground="red")
            self._set_status("Boundary detection failed.")
            return
        self.inner_roi = inner
        self.outer_roi = outer
        self._update_boundary_label()
        self._refresh_controls()
        self._show_boundary_overlay()
        self._fit_to_frame()

    def _start_manual_boundary(self) -> None:
        if self.warped_image is None:
            return
        self._mode       = "draw_boundary"
        self._drag_start = None
        self.inner_roi   = None
        self.contour     = None
        self._labels      = None
        self._included    = set()
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
        self.display_image = self.warped_image.copy()
        if self.outer_roi:
            self._draw_outer_on(self.display_image)
        self.lbl_boundary.config(text="Drag to define inner", foreground="#cc8800")
        self._set_status("Drag to define the inner frame boundary.")
        self._refresh_controls()
        self._redraw()

    def _update_boundary_label(self) -> None:
        parts = []
        if self.inner_roi:
            x, y, w, h = self.inner_roi
            parts.append(
                f"Inner {w}x{h} px  "
                f"({w/self.scale_px_per_mm:.1f}x{h/self.scale_px_per_mm:.1f} mm)")
        if self.outer_roi:
            x, y, w, h = self.outer_roi
            parts.append(
                f"Outer {w}x{h} px  "
                f"({w/self.scale_px_per_mm:.1f}x{h/self.scale_px_per_mm:.1f} mm)")
        if parts:
            self.lbl_boundary.config(text="\n".join(parts), foreground="green")
            self._set_status("Boundary set.  Use 'Fit view to frame' then trace.")
            self._collapse_section(5)
        else:
            self.lbl_boundary.config(text="Not set", foreground="gray")

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Object selection (region segmentation)
    # ------------------------------------------------------------------

    def _start_select(self) -> None:
        if self.warped_image is None or self.inner_roi is None:
            return
        self._mode = "select_object"
        self._advance_to_step(6)      # collapse steps 1-5

        if self.var_selmethod.get() == "sam":
            self._start_sam_select()
            return

        self._segment_now()
        self.btn_select.config(text="Re-segment & select")
        self._set_status(
            "Left-click a region to include it in the object, right-click to "
            "exclude it.  Drag to pan.")
        self._refresh_controls()
        self._redraw_selection()

    def _on_selmethod_change(self) -> None:
        sam = self.var_selmethod.get() == "sam"
        if sam:
            self.lbl_selhelp.config(
                text=("AI (SAM): left-click on the object to select it, "
                      "right-click to remove parts.  Uses your GPU if present."))
            self.btn_select.config(text="Start AI selection")
        else:
            self.lbl_selhelp.config(
                text=("Regions: the frame is split into coloured areas; "
                      "left-click to include, right-click to exclude."))
            self.btn_select.config(text="Segment & select")
        # Clear any in-progress selection when switching method.
        self._included = set()
        self._sam_points = []
        self._sam_labels = []
        self._sam_mask = None
        self.contour = None
        if self._mode == "select_object":
            self._redraw_selection()

    # ---- SAM (AI) selection ------------------------------------------------

    def _start_sam_select(self) -> None:
        if not self._sam.is_available():
            messagebox.showinfo(
                "AI selection",
                "The 'ultralytics' package is not installed.\n\n"
                "Install it with:\n    pip install ultralytics\n\n"
                "Then restart.  A GPU is used automatically if available.")
            self.var_selmethod.set("regions")
            self._on_selmethod_change()
            return
        if not self._sam_loaded:
            self._set_status("Loading the AI model (first run downloads it)...")
            self.update_idletasks()
            ok, msg = self._sam.load()
            if not ok:
                messagebox.showerror("AI selection", msg)
                self.var_selmethod.set("regions")
                self._on_selmethod_change()
                return
            self._sam_loaded = True
            self._set_status(msg)
        self._sam.set_image(self.warped_image)
        self._sam_points = []
        self._sam_labels = []
        self._sam_mask = None
        self.contour = None
        self.btn_select.config(text="Restart AI selection")
        self._set_status(
            "Left-click on the object to select it.  Right-click to remove "
            "parts.  Drag to pan.")
        self._refresh_controls()
        self._redraw_selection()

    def _sam_click(self, ix: float, iy: float, positive: bool) -> None:
        self._sam_points.append([float(ix), float(iy)])
        self._sam_labels.append(1 if positive else 0)
        self._set_status("Running AI segmentation...")
        self.update_idletasks()
        mask = self._sam.predict(self._sam_points, self._sam_labels)
        if mask is None:
            self._set_status("AI returned no mask there.  Try another click.")
            # Drop the click that produced nothing.
            self._sam_points.pop()
            self._sam_labels.pop()
            return
        if self.inner_roi is not None:
            mask = self._clip_to_inner(mask)
        self._sam_mask = mask
        # Always extract the raw contour during clicking so the smooth step
        # doesn't produce degenerate output while the user is still refining.
        self.contour = mask_to_contour(mask, smooth_amount=0)
        if self.contour is not None:
            area = cv2.contourArea(self.contour) / (self.scale_px_per_mm ** 2)
            self.lbl_trace.config(text=f"Selecting  {area:.1f} mm\u00b2",
                                  foreground="#1a7a1a")
        self._set_status("AI mask updated.  Refine with more clicks, or Finish.")
        self._refresh_controls()
        self._redraw_selection()

    def _segment_now(self) -> None:
        """Run segmentation and make the automatic first guess."""
        if self.warped_image is None or self.inner_roi is None:
            return
        fineness = self.var_fineness.get()
        labels, n = segment_regions(self.warped_image, self.inner_roi, fineness)
        self._labels = labels
        self._n_labels = n
        self._included = guess_object_regions(labels, self.inner_roi)
        self._update_selection_contour()

    def _resegment(self) -> None:
        if self._mode != "select_object":
            self._start_select()
            return
        self._segment_now()
        self._set_status(f"Re-segmented into {self._n_labels} regions.")
        self._redraw_selection()

    def _on_fineness_change(self, _=None) -> None:
        self.lbl_fineness_val.config(text=f"{self.var_fineness.get()} ")
        # Re-segment live (debounced) if we are actively selecting.
        if self._mode == "select_object":
            if self._reseg_job:
                self.after_cancel(self._reseg_job)
            self._reseg_job = self.after(350, self._resegment)

    def _region_at(self, ix: float, iy: float) -> int:
        if self._labels is None:
            return 0
        x, y = int(round(ix)), int(round(iy))
        h, w = self._labels.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            return int(self._labels[y, x])
        return 0

    def _selection_click(self, ix: float, iy: float, add: bool) -> None:
        if self.var_selmethod.get() == "sam":
            self._sam_click(ix, iy, positive=add)
            return
        lab = self._region_at(ix, iy)
        if lab <= 0:
            return
        if add:
            self._included.add(lab)
        else:
            self._included.discard(lab)
        self._update_selection_contour()
        self._redraw_selection()

    def _clip_to_inner(self, mask):
        if self.inner_roi is None:
            return mask
        x, y, w, h = self.inner_roi
        clip = np.zeros_like(mask)
        clip[y:y+h, x:x+w] = mask[y:y+h, x:x+w]
        return clip

    def _clear_selection(self) -> None:
        self._included = set()
        self._sam_points = []
        self._sam_labels = []
        self._sam_mask = None
        self.contour = None
        self.lbl_trace.config(text="No selection", foreground="gray")
        self._set_status("Selection cleared.")
        self._refresh_controls()
        self._redraw_selection()

    def _finish_selection(self) -> None:
        # In region mode, recompute from labels; in SAM mode the contour is
        # already derived from the mask on each click.
        if self.var_selmethod.get() != "sam":
            self._update_selection_contour()
        if self.contour is None:
            self.lbl_trace.config(text="Empty selection", foreground="red")
            return
        self._mode = "idle"
        self.btn_select.config(
            text="Start AI selection" if self.var_selmethod.get() == "sam"
            else "Segment & select")
        area = cv2.contourArea(self.contour) / (self.scale_px_per_mm ** 2)
        self.lbl_trace.config(
            text=f"Selected  {area:.1f} mm\u00b2", foreground="green")
        self._set_status(
            f"Selection finished  ({area:.1f} mm\u00b2).  Export when ready.")
        self._refresh_controls()
        self._show_contour_overlay()

    def _has_selection(self) -> bool:
        if self.var_selmethod.get() == "sam":
            return self._sam_mask is not None
        return bool(self._included)

    def _update_selection_contour(self) -> None:
        mask = labels_to_mask(self._labels, self._included) \
            if self._labels is not None else None
        if mask is None:
            self.contour = None
            self._refresh_controls()
            return
        cnt = mask_to_contour(mask, smooth_amount=0)
        self.contour = cnt
        if cnt is not None:
            area = cv2.contourArea(cnt) / (self.scale_px_per_mm ** 2)
            self.lbl_trace.config(
                text=f"Selecting  {area:.1f} mm\u00b2", foreground="#1a7a1a")
        self._refresh_controls()

    def _apply_smoothing(self) -> None:
        """Apply the smoothing slider to the current contour and redraw."""
        smooth = self.var_smooth.get()
        # Re-derive the contour from the source mask with smoothing applied.
        if self.var_selmethod.get() == "sam" and self._sam_mask is not None:
            mask = self._sam_mask
        elif self._labels is not None and self._included:
            mask = labels_to_mask(self._labels, self._included)
        else:
            return
        if mask is None:
            return
        cnt = mask_to_contour(mask, smooth_amount=smooth, straight_tol=3.0)
        if cnt is None:
            self._set_status("Smoothing produced no contour.  Try a lower value.")
            return
        self.contour = cnt
        area = cv2.contourArea(cnt) / (self.scale_px_per_mm ** 2)
        self.lbl_trace.config(text=f"Smoothed  {area:.1f} mm\u00b2",
                              foreground="green")
        self._set_status(
            f"Smoothing applied (level {smooth}).  Export when ready, or "
            "adjust and apply again.")
        self._refresh_controls()
        self._redraw_selection()

    def _redraw_selection(self) -> None:
        if self.warped_image is None:
            return
        vis = self.warped_image.copy()

        sam_mode = self.var_selmethod.get() == "sam"

        if (not sam_mode and self._labels is not None
                and self.var_show_overlay.get()):
            vis = region_overlay(vis, self._labels, self._included)

        # SAM mask: tint the selected pixels green.
        if sam_mode and self._sam_mask is not None:
            green = np.zeros_like(vis)
            green[:, :] = (0, 200, 0)
            m = self._sam_mask > 0
            vis[m] = (0.55 * vis[m] + 0.45 * green[m]).astype(np.uint8)
            # Draw the prompt points: green = include, red = exclude.
            for (px, py), lab in zip(self._sam_points, self._sam_labels):
                col = (0, 220, 0) if lab == 1 else (0, 0, 230)
                cv2.circle(vis, (int(px), int(py)), 5, col, -1, cv2.LINE_AA)
                cv2.circle(vis, (int(px), int(py)), 6, (255, 255, 255), 1, cv2.LINE_AA)

        if self.inner_roi:
            x, y, w, h = self.inner_roi
            cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 229, 255), 1)

        if self.contour is not None:
            cv2.drawContours(vis, [self.contour], -1, (0, 220, 0), 2)

        self.display_image = vis
        self._redraw()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _export_svg(self) -> None:
        if self.contour is None:
            return
        path = filedialog.asksaveasfilename(
            title="Export SVG", defaultextension=".svg",
            filetypes=[("SVG", "*.svg"), ("All files", "*.*")])
        if not path:
            return
        if export_svg(self.contour, self.scale_px_per_mm, path):
            self._set_status(f"SVG saved  {os.path.basename(path)}")
        else:
            messagebox.showerror("Export error", "Could not write SVG.")

    def _export_stl(self) -> None:
        if self.contour is None:
            return
        try:
            thickness = float(self.var_thick.get())
        except ValueError:
            messagebox.showerror("Input error", "Invalid thickness.")
            return
        path = filedialog.asksaveasfilename(
            title="Export STL", defaultextension=".stl",
            filetypes=[("STL", "*.stl"), ("All files", "*.*")])
        if not path:
            return
        ok, err = export_stl(self.contour, self.scale_px_per_mm, thickness, path)
        if ok:
            self._set_status(f"STL saved  {os.path.basename(path)}")
        else:
            messagebox.showerror("Export error", err)

    def _on_right_click(self, event: tk.Event) -> None:
        """Right-click excludes a region during object selection."""
        if self._mode != "select_object":
            return
        ix, iy = self._canvas_to_image(event.x, event.y)
        if ix is not None:
            self._selection_click(ix, iy, add=False)

    def _on_press(self, event: tk.Event) -> None:
        self._press_pos     = (event.x, event.y)
        self._press_time    = time.time()
        self._last_drag_pos = (event.x, event.y)
        self._is_dragging   = False
        if self._mode in ("draw_boundary", "crop"):
            ix, iy = self._canvas_to_image(event.x, event.y)
            if ix is not None:
                self._drag_start = (int(ix), int(iy))

    def _on_motion(self, event: tk.Event) -> None:
        if self._press_pos is None:
            return
        total_dx = event.x - self._press_pos[0]
        total_dy = event.y - self._press_pos[1]
        if (total_dx ** 2 + total_dy ** 2) ** 0.5 > CLICK_MAX_MOVE:
            self._is_dragging = True

        if not self._is_dragging:
            self._last_drag_pos = (event.x, event.y)
            return

        if self._mode in ("draw_boundary", "crop") and self._drag_start is not None:
            cx0, cy0 = self._image_to_canvas(*self._drag_start)
            if self._drag_rect_id:
                self.canvas.delete(self._drag_rect_id)
            colour = "#ff9500" if self._mode == "crop" else "#00e5ff"
            self._drag_rect_id = self.canvas.create_rectangle(
                cx0, cy0, event.x, event.y, outline=colour, width=2)
        else:
            # Pan in idle / marker / select modes.
            if (self._last_drag_pos and self._disp_scale > 0
                    and self._view_cx is not None):
                ddx = event.x - self._last_drag_pos[0]
                ddy = event.y - self._last_drag_pos[1]
                self._view_cx -= ddx / self._disp_scale
                self._view_cy -= ddy / self._disp_scale
                self._redraw()
        self._last_drag_pos = (event.x, event.y)

    def _on_release(self, event: tk.Event) -> None:
        if self._press_pos is None:
            return
        elapsed  = time.time() - self._press_time
        dx       = event.x - self._press_pos[0]
        dy       = event.y - self._press_pos[1]
        is_click = (elapsed < CLICK_MAX_TIME
                    and (dx**2 + dy**2) ** 0.5 < CLICK_MAX_MOVE)

        if self._mode == "place_markers" and is_click:
            ix, iy = self._canvas_to_image(event.x, event.y)
            if ix is not None:
                self._place_marker(ix, iy)

        elif self._mode == "select_holes" and is_click:
            ix, iy = self._canvas_to_image(event.x, event.y)
            if ix is not None:
                self._toggle_hole(ix, iy)

        elif self._mode == "select_object" and is_click:
            ix, iy = self._canvas_to_image(event.x, event.y)
            if ix is not None:
                self._selection_click(ix, iy, add=True)

        elif self._mode == "crop" and self._is_dragging and self._drag_start:
            ix, iy = self._canvas_to_image(event.x, event.y)
            if ix is not None:
                x1, y1 = self._drag_start
                x2, y2 = int(ix), int(iy)
                rw, rh = abs(x2 - x1), abs(y2 - y1)
                if rw >= 20 and rh >= 20:
                    self._apply_crop((min(x1, x2), min(y1, y2), rw, rh))
            if self._drag_rect_id:
                self.canvas.delete(self._drag_rect_id)
                self._drag_rect_id = None

        elif self._mode == "draw_boundary" and self._is_dragging and self._drag_start:
            ix, iy = self._canvas_to_image(event.x, event.y)
            if ix is not None:
                x1, y1 = self._drag_start
                x2, y2 = int(ix), int(iy)
                rw, rh = abs(x2 - x1), abs(y2 - y1)
                if rw >= 10 and rh >= 10:
                    self._mode     = "idle"
                    self.inner_roi = (min(x1, x2), min(y1, y2), rw, rh)
                    self._update_boundary_label()
                    self._refresh_controls()
                    self._show_boundary_overlay()
            if self._drag_rect_id:
                self.canvas.delete(self._drag_rect_id)
                self._drag_rect_id = None

        self._press_pos     = None
        self._last_drag_pos = None
        self._drag_start    = None
        self._is_dragging   = False

    # ---- zoom / pan -------------------------------------------------------

    def _on_mousewheel(self, event: tk.Event) -> None:
        factor = 1.15 if (getattr(event, "delta", 0) > 0
                          or event.num == 4) else 1.0 / 1.15
        self._zoom_at(event.x, event.y, factor)

    def _zoom_at(self, cx: int, cy: int, factor: float) -> None:
        if self.display_image is None or self._base_scale == 0:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if self._view_cx is None:
            ih, iw = self.display_image.shape[:2]
            self._view_cx, self._view_cy = iw / 2.0, ih / 2.0
        old_eff       = self._base_scale * self._zoom
        img_x         = (cx - cw / 2) / old_eff + self._view_cx
        img_y         = (cy - ch / 2) / old_eff + self._view_cy
        self._zoom    = max(0.5, min(30.0, self._zoom * factor))
        new_eff       = self._base_scale * self._zoom
        self._view_cx = img_x - (cx - cw / 2) / new_eff
        self._view_cy = img_y - (cy - ch / 2) / new_eff
        self._redraw()

    def _on_pan_start(self, event: tk.Event) -> None:
        self._last_drag_pos = (event.x, event.y)

    def _on_pan_drag(self, event: tk.Event) -> None:
        if self._last_drag_pos is None or self._disp_scale == 0:
            return
        ddx, ddy        = event.x - self._last_drag_pos[0], event.y - self._last_drag_pos[1]
        self._last_drag_pos = (event.x, event.y)
        if self._view_cx is not None:
            self._view_cx -= ddx / self._disp_scale
            self._view_cy -= ddy / self._disp_scale
        self._redraw()

    def _reset_view(self) -> None:
        self._zoom = 1.0
        if self.display_image is not None:
            ih, iw = self.display_image.shape[:2]
            self._view_cx, self._view_cy = iw / 2.0, ih / 2.0
        else:
            self._view_cx = self._view_cy = None
        self._redraw()

    def _fit_to_frame(self) -> None:
        roi = self.outer_roi or self.inner_roi
        if roi is None or self.display_image is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            self.after(80, self._fit_to_frame)
            return
        x, y, w, h     = roi
        ih, iw          = self.display_image.shape[:2]
        self._base_scale = min(cw / iw, ch / ih)
        self._view_cx    = x + w / 2.0
        self._view_cy    = y + h / 2.0
        zoom_x           = (cw / (w * self._base_scale)) * 0.90
        zoom_y           = (ch / (h * self._base_scale)) * 0.90
        self._zoom       = min(zoom_x, zoom_y)
        self._redraw()

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def _canvas_to_image(
        self, cx: int, cy: int
    ) -> Tuple[Optional[float], Optional[float]]:
        if self.display_image is None or self._disp_scale == 0:
            return None, None
        ix = (cx - self._disp_off[0]) / self._disp_scale
        iy = (cy - self._disp_off[1]) / self._disp_scale
        ih, iw = self.display_image.shape[:2]
        if -20 < ix < iw + 20 and -20 < iy < ih + 20:
            return ix, iy
        return None, None

    def _image_to_canvas(self, ix: float, iy: float) -> Tuple[float, float]:
        return (
            ix * self._disp_scale + self._disp_off[0],
            iy * self._disp_scale + self._disp_off[1],
        )

    def _redraw(self) -> None:
        if self.display_image is None:
            return
        ih, iw = self.display_image.shape[:2]
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        self._base_scale = min(cw / iw, ch / ih)
        if self._view_cx is None:
            self._view_cx, self._view_cy = iw / 2.0, ih / 2.0

        eff              = self._base_scale * self._zoom
        self._disp_scale = eff
        ox               = cw / 2 - self._view_cx * eff
        oy               = ch / 2 - self._view_cy * eff
        self._disp_off   = (ox, oy)

        x0 = max(0,  int((-ox) / eff))
        y0 = max(0,  int((-oy) / eff))
        x1 = min(iw, int((cw - ox) / eff) + 2)
        y1 = min(ih, int((ch - oy) / eff) + 2)
        if x1 <= x0 or y1 <= y0:
            return

        crop = self.display_image[y0:y1, x0:x1]
        nw   = max(1, int((x1 - x0) * eff))
        nh   = max(1, int((y1 - y0) * eff))
        rsmp = Image.NEAREST if eff > 4 else Image.LANCZOS
        rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil  = Image.fromarray(rgb).resize((nw, nh), rsmp)
        self._tk_img = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(
            int(ox + x0 * eff), int(oy + y0 * eff),
            anchor="nw", image=self._tk_img)

    # ---- overlays --------------------------------------------------------

    def _draw_outer_on(self, vis: np.ndarray) -> None:
        if self.outer_roi is None:
            return
        x, y, w, h = self.outer_roi
        dash = max(12, min(w, h) // 6)
        col  = (0, 160, 255)
        for sx, sy, dx, dy in [
            (x,     y,     1, 1), (x+w,   y,     -1,  1),
            (x+w,   y+h,  -1,-1), (x,     y+h,    1, -1),
        ]:
            cv2.line(vis, (sx, sy), (sx + dx*dash, sy), col, 2)
            cv2.line(vis, (sx, sy), (sx, sy + dy*dash), col, 2)
        cv2.putText(vis, "outer", (x+4, y-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

    def _show_found_holes_overlay(self) -> None:
        img = self._working_img
        if img is None:
            return
        vis = img.copy()
        for i, (hx, hy, hr) in enumerate(self._found_holes):
            cx, cy = int(hx), int(hy)
            r      = max(8, int(hr) + 4)
            if i in self._selected_holes:
                order = self._selected_holes.index(i)
                col   = self.MARKER_COLOURS[order % 4]
                cv2.circle(vis, (cx, cy), r, col, -1)
                cv2.circle(vis, (cx, cy), r + 3, (255, 255, 255), 2)
                cv2.putText(vis, str(order + 1), (cx + r + 4, cy + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                cv2.circle(vis, (cx, cy), r, (0, 200, 200), 2)
        self.display_image = vis
        self._redraw()

    def _show_markers_overlay(self) -> None:
        img = self._working_img
        if img is None or self.marker_pts is None:
            return
        vis = img.copy()
        for pt, col, lbl in zip(
            self.marker_pts, self.MARKER_COLOURS, self.MARKER_LABELS
        ):
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(vis, (x, y), 10, col, -1)
            cv2.circle(vis, (x, y), 13, (255, 255, 255), 2)
            cv2.putText(vis, lbl, (x+16, y+6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        self.display_image = vis
        self._redraw()

    def _show_pending_markers_overlay(self) -> None:
        img = self._working_img
        if img is None:
            return
        vis = img.copy()
        for pt, col, lbl in zip(
            self._pending_markers, self.MARKER_COLOURS, self.MARKER_LABELS
        ):
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(vis, (x, y), 10, col, -1)
            cv2.putText(vis, lbl, (x+16, y+6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        self.display_image = vis
        self._redraw()

    def _show_boundary_overlay(self) -> None:
        if self.warped_image is None:
            return
        vis = self.warped_image.copy()
        self._draw_outer_on(vis)
        if self.inner_roi:
            x, y, w, h = self.inner_roi
            cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 229, 255), 2)
            cv2.putText(vis, "inner", (x+4, y-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 229, 255), 1)
        self.display_image = vis
        self._redraw()

    def _show_contour_overlay(self) -> None:
        if self.warped_image is None:
            return
        vis = self.warped_image.copy()
        self._draw_outer_on(vis)
        if self.inner_roi:
            x, y, w, h = self.inner_roi
            cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 229, 255), 1)
        if self.contour is not None:
            cv2.drawContours(vis, [self.contour], -1, (0, 220, 0), 2)
        self.display_image = vis
        self._redraw()

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    # ------------------------------------------------------------------
    # Test dialog
    # ------------------------------------------------------------------

    def _open_test_dialog(self) -> None:
        image = self._working_img if self._working_img is not None else self.orig_image
        if image is None:
            path = filedialog.askopenfilename(
                title="Open image for test",
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                           ("All files", "*.*")])
            if not path:
                return
            image = cv2.imread(path)
            if image is None:
                messagebox.showerror("Error", "Could not read image.")
                return
        TestDialog(self, image)


# ---------------------------------------------------------------------------
# Test dialog
# ---------------------------------------------------------------------------

class TestDialog(tk.Toplevel):
    LABEL_NAMES = {"tl": "Top-left", "tr": "Top-right",
                   "br": "Bottom-right", "bl": "Bottom-left"}

    def __init__(self, parent: tk.Tk, image: np.ndarray) -> None:
        super().__init__(parent)
        self.title("Frame detection test")
        self.resizable(True, True)
        self.grab_set()
        self._image  = image
        self._tk_img = None
        self._build_ui()
        self._run_test()
        self.update_idletasks()
        pw = parent.winfo_x() + parent.winfo_width()  // 2
        ph = parent.winfo_y() + parent.winfo_height() // 2
        self.geometry(f"1100x680+{pw-550}+{ph-340}")

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, bg="#1a1a1a", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(6,3), pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._draw_image())
        right = ttk.Frame(self, padding=(0,6,6,6))
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        ttk.Label(right, text="Detection report",
                  font=("", 11, "bold")).grid(row=0, column=0, sticky="w", pady=(0,4))
        _t = getattr(parent, "_theme", None)
        _txt_bg = _t["report"] if _t else "#f4f4f4"
        _txt_fg = _t["text"]   if _t else "#111"
        self.txt = tk.Text(right, width=32, wrap="word", relief="flat",
                           font=("Courier", 9), state="disabled",
                           bg=_txt_bg, fg=_txt_fg)
        self.txt.grid(row=1, column=0, sticky="nsew")
        sb = ttk.Scrollbar(right, orient="vertical", command=self.txt.yview)
        sb.grid(row=1, column=1, sticky="ns")
        self.txt.config(yscrollcommand=sb.set)
        self.txt.tag_config("ok",   foreground="#3fb950")
        self.txt.tag_config("fail", foreground="#f85149")
        self.txt.tag_config("head", font=("Courier", 9, "bold"))
        self.txt.tag_config("dim",  foreground="#888")
        ttk.Button(right, text="Close", command=self.destroy).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(6,0))

    def _run_test(self) -> None:
        self._report   = diagnose_markers(self._image)
        self._diag_img = build_diagnostic_image(self._image, self._report)
        self._draw_image()
        self._write_report()

    def _draw_image(self) -> None:
        if not hasattr(self, "_diag_img"):
            return
        img = self._diag_img
        h, w = img.shape[:2]
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            self.after(50, self._draw_image); return
        scale = min(cw/w, ch/h)
        nw, nh = int(w*scale), int(h*scale)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image((cw-nw)//2, (ch-nh)//2,
                                  anchor="nw", image=self._tk_img)

    def _write_report(self) -> None:
        r = self._report
        t = self.txt
        t.config(state="normal")
        t.delete("1.0", "end")

        def line(text="", tag=""):
            t.insert("end", text+"\n", tag)

        line("RESULT:  PASS" if r["success"] else "RESULT:  FAIL",
             "ok" if r["success"] else "fail")
        line()
        line("Image", "head")
        line(f"  Size : {r['img_w']} x {r['img_h']} px", "dim")
        line()
        line("Detection", "head")
        approach = r.get("approach")
        if approach == "enclosing_quad":
            line("  Method   : enclosing-quad search", "ok")
        else:
            line("  Method   : no valid quad found", "fail")
        line(f"  Candidate holes : {len(r.get('blobs_normal', []))}", "dim")
        line()
        line("Per quadrant", "head")
        for key, name in self.LABEL_NAMES.items():
            q = r["quadrant_results"].get(key, {})
            if q.get("found") and q.get("blob"):
                b = q["blob"]
                line(f"  {name}:  OK", "ok")
                line(f"    circularity : {b['circ']:.3f}", "dim")
                line(f"    area        : {b['area']:.0f} px", "dim")
                line(f"    position    : ({b['cx']:.0f}, {b['cy']:.0f})", "dim")
                line(f"    candidates  : {q['n_candidates']}", "dim")
            else:
                line(f"  {name}:  NOT FOUND", "fail")
                line(f"    candidates  : {q.get('n_candidates',0)}", "dim")
            line()
        if not r["success"]:
            line("Suggestions", "head")
            for s in ["Ensure strong contrast between",
                      "  frame and background.",
                      "Make marker holes larger.",
                      "Use diffuse, even lighting.",
                      "Keep whole frame in shot."]:
                line(f"  {s}", "dim")
        t.config(state="disabled")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    App().mainloop()
