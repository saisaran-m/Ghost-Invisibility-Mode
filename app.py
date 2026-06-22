import os
import time
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk

# Import our image processing engine
from effects import SelfieSegmenter, GhostEffectEngine, HandGestureController, MEDIAPIPE_AVAILABLE

class GhostInvisibilityApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Ghost / Invisibility Mode - Computer Vision Engine")
        self.root.geometry("1150x750")
        self.root.configure(bg="#121214")
        
        # Make the app responsive
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        # App state variables
        self.cap = None
        self.camera_idx = 0
        self.is_running = False
        self.raw_frame = None
        self.processed_frame = None
        self.background_frame = None
        
        # HSV Cloak Ranges (Default Green)
        self.hsv_lower = np.array([35, 40, 40])
        self.hsv_upper = np.array([85, 255, 255])
        
        # Hand Gestures variables
        self.enable_gestures_var = tk.BooleanVar(value=False)
        self.gesture_bg_capture_start_time = 0
        self.gesture_freeze_start_time = 0
        self.last_switch_tab_time = 0
        
        # Color picker display variables
        self.sampled_color_text = "None (Click camera feed to sample)"
        self.sampling_feedback_time = 0
        self.sampling_feedback_msg = ""
        
        # Initialize processing engine
        self.engine = GhostEffectEngine()
        self.segmenter = SelfieSegmenter(model_selection=0) # 0 = general selfie segmenter, 1 = landscape (faster)
        self.hand_controller = HandGestureController()

        # Style Configuration
        self.setup_styles()

        # Layout Setup
        self.create_widgets()
        
        # Auto-detect cameras
        self.detect_cameras()
        
        # Start webcam loop
        self.start_webcam()

    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use("clam")
        
        # Dark Theme Palette
        # Background: #121214 (Darkest), #1e1e24 (Sidebar), #2e2e38 (Widget container)
        # Accents: #00adb5 (Cyan Highlight), #ff2e63 (Pink/Red warning)
        # Text: #eeeeee
        
        self.style.configure(".", bg="#121214", fg="#eeeeee", fieldbackground="#2e2e38")
        
        # Frame styles
        self.style.configure("Sidebar.TFrame", background="#1e1e24")
        self.style.configure("Card.TFrame", background="#2e2e38", borderwidth=1, relief="flat")
        self.style.configure("Notebook.TFrame", background="#1e1e24")
        
        # Label styles
        self.style.configure("TLabel", background="#1e1e24", foreground="#eeeeee", font=("Segoe UI", 10))
        self.style.configure("Header.TLabel", background="#1e1e24", foreground="#00adb5", font=("Segoe UI", 16, "bold"))
        self.style.configure("Subheader.TLabel", background="#2e2e38", foreground="#00adb5", font=("Segoe UI", 11, "bold"))
        self.style.configure("Status.TLabel", background="#121214", foreground="#888888", font=("Segoe UI", 9, "italic"))
        self.style.configure("Warning.TLabel", background="#2e2e38", foreground="#ff2e63", font=("Segoe UI", 10, "bold"))
        
        # Button styles
        self.style.configure("TButton", background="#393e46", foreground="#eeeeee", borderwidth=0, font=("Segoe UI", 10, "bold"), padding=8)
        self.style.map("TButton",
            background=[("active", "#00adb5"), ("pressed", "#008c92")],
            foreground=[("active", "#121214"), ("pressed", "#121214")]
        )
        
        self.style.configure("Accent.TButton", background="#00adb5", foreground="#121214", borderwidth=0, font=("Segoe UI", 10, "bold"), padding=8)
        self.style.map("Accent.TButton",
            background=[("active", "#00d1dc"), ("pressed", "#00adb5")],
            foreground=[("active", "#121214"), ("pressed", "#121214")]
        )

        self.style.configure("Danger.TButton", background="#ff2e63", foreground="#eeeeee", borderwidth=0, font=("Segoe UI", 10, "bold"), padding=8)
        self.style.map("Danger.TButton",
            background=[("active", "#ff5c85"), ("pressed", "#d61f4e")]
        )

        # Tab styles (Notebook)
        self.style.configure("TNotebook", background="#1e1e24", borderwidth=0)
        self.style.configure("TNotebook.Tab", background="#2e2e38", foreground="#888888", font=("Segoe UI", 9, "bold"), padding=(10, 6))
        self.style.map("TNotebook.Tab",
            background=[("selected", "#1e1e24"), ("active", "#393e46")],
            foreground=[("selected", "#00adb5"), ("active", "#eeeeee")]
        )
        
        # Scale/Slider styles
        self.style.configure("Horizontal.TScale", background="#2e2e38", troughcolor="#1e1e24", slidercolor="#00adb5")

    def create_widgets(self):
        # ----------------------------------------------------
        # SIDEBAR (LEFT)
        # ----------------------------------------------------
        sidebar = ttk.Frame(self.root, style="Sidebar.TFrame", padding=15)
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.columnconfigure(0, weight=1)

        # Header Title
        title_lbl = ttk.Label(sidebar, text="GHOST / INVISIBILITY ENGINE", style="Header.TLabel")
        title_lbl.grid(row=0, column=0, pady=(0, 20), sticky="w")
        
        # ------------------ CAMERA CONTROLS CARD ------------------
        cam_card = ttk.Frame(sidebar, style="Card.TFrame", padding=10)
        cam_card.grid(row=1, column=0, pady=(0, 15), sticky="ew")
        cam_card.columnconfigure(1, weight=1)
        
        ttk.Label(cam_card, text="Camera Setup", style="Subheader.TLabel").grid(row=0, column=0, columnspan=2, pady=(0, 10), sticky="w")
        
        ttk.Label(cam_card, text="Source:", background="#2e2e38").grid(row=1, column=0, sticky="w", pady=5)
        self.cam_combo = ttk.Combobox(cam_card, values=["0", "1", "2"], width=5, state="readonly")
        self.cam_combo.current(0)
        self.cam_combo.grid(row=1, column=1, sticky="w", padx=10, pady=5)
        self.cam_combo.bind("<<ComboboxSelected>>", self.change_camera)
        
        # Background capture button
        self.cap_bg_btn = ttk.Button(cam_card, text="Capture Background", style="Accent.TButton", command=self.capture_background)
        self.cap_bg_btn.grid(row=2, column=0, columnspan=2, pady=10, sticky="ew")
        
        self.bg_status_lbl = ttk.Label(cam_card, text="Background: Empty (Step out of frame and click)", background="#2e2e38", foreground="#ff2e63", font=("Segoe UI", 9))
        self.bg_status_lbl.grid(row=3, column=0, columnspan=2, sticky="w", pady=2)
        
        # Enable Hand Gestures Checkbutton
        self.gesture_check = ttk.Checkbutton(cam_card, text="Enable Hand Gestures", variable=self.enable_gestures_var, command=self.on_gesture_toggle)
        self.gesture_check.grid(row=4, column=0, columnspan=2, sticky="w", pady=5)

        # ------------------ EFFECT MODE SELECTOR ------------------
        ttk.Label(sidebar, text="Choose Ghost Effect", style="TLabel", font=("Segoe UI", 10, "bold")).grid(row=2, column=0, pady=(10, 5), sticky="w")
        
        self.notebook = ttk.Notebook(sidebar, style="TNotebook")
        self.notebook.grid(row=3, column=0, sticky="nsew", pady=(0, 15))
        
        # Tabs container setup
        self.tab_ai = ttk.Frame(self.notebook, style="Notebook.TFrame", padding=10)
        self.tab_cloak = ttk.Frame(self.notebook, style="Notebook.TFrame", padding=10)
        self.tab_trail = ttk.Frame(self.notebook, style="Notebook.TFrame", padding=10)
        self.tab_sub = ttk.Frame(self.notebook, style="Notebook.TFrame", padding=10)
        self.tab_freeze = ttk.Frame(self.notebook, style="Notebook.TFrame", padding=10)

        self.notebook.add(self.tab_ai, text="AI Invisibility")
        self.notebook.add(self.tab_cloak, text="Color Cloak")
        self.notebook.add(self.tab_trail, text="Ghost Trail")
        self.notebook.add(self.tab_sub, text="Motion Mask")
        self.notebook.add(self.tab_freeze, text="Time Freeze")

        # ------------------ TAB 1: AI INVISIBILITY (MEDIAPIPE) ------------------
        self.tab_ai.columnconfigure(0, weight=1)
        if not MEDIAPIPE_AVAILABLE:
            warn_lbl = ttk.Label(self.tab_ai, text="AI Mode Unavailable on Python 3.13\n(MediaPipe is not installed)", style="Warning.TLabel", justify="center")
            warn_lbl.grid(row=0, column=0, pady=10, sticky="ew")
            
            hint_lbl = ttk.Label(self.tab_ai, text="Setup Python 3.12 virtualenv\nto enable AI Selfie Segmentation.", font=("Segoe UI", 9), foreground="#888888", justify="center")
            hint_lbl.grid(row=1, column=0, pady=5, sticky="ew")
        else:
            ttk.Label(self.tab_ai, text="Uses AI Selfie Segmentation").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
            
            # AI Transparency Slider (Alpha)
            ttk.Label(self.tab_ai, text="Ghost Transparency:").grid(row=1, column=0, sticky="w", pady=(5, 2))
            self.ai_alpha_val = tk.DoubleVar(value=0.0)
            self.ai_alpha_scale = ttk.Scale(self.tab_ai, from_=0.0, to_=1.0, variable=self.ai_alpha_val, orient="horizontal", style="Horizontal.TScale")
            self.ai_alpha_scale.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 10))
            
            # Threshold slider
            ttk.Label(self.tab_ai, text="Segmentation Confidence Threshold:").grid(row=3, column=0, sticky="w", pady=(5, 2))
            self.ai_thresh_val = tk.DoubleVar(value=0.15)
            self.ai_thresh_scale = ttk.Scale(self.tab_ai, from_=0.01, to_=0.9, variable=self.ai_thresh_val, orient="horizontal", style="Horizontal.TScale")
            self.ai_thresh_scale.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 10))

        # ------------------ TAB 2: COLOR CLOAK (CHROMA KEY) ------------------
        self.tab_cloak.columnconfigure(0, weight=1)
        ttk.Label(self.tab_cloak, text="Harry Potter Invisibility Cloak\nClick on preview to pick cloak color!").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        
        # Dynamic color display card
        self.color_box_frame = tk.Frame(self.tab_cloak, height=25, bg="#00ff00", bd=1, relief="sunken")
        self.color_box_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=5)
        
        self.color_lbl = ttk.Label(self.tab_cloak, text="Target HSV: [35, 40, 40] to [85, 255, 255]")
        self.color_lbl.grid(row=2, column=0, columnspan=2, sticky="w", pady=2)
        
        # Cloak Transparency Slider
        ttk.Label(self.tab_cloak, text="Cloak Transparency:").grid(row=3, column=0, sticky="w", pady=(8, 2))
        self.cloak_alpha_val = tk.DoubleVar(value=0.0)
        self.cloak_alpha_scale = ttk.Scale(self.tab_cloak, from_=0.0, to_=1.0, variable=self.cloak_alpha_val, orient="horizontal", style="Horizontal.TScale")
        self.cloak_alpha_scale.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        
        # Sliders to tune tolerance
        ttk.Label(self.tab_cloak, text="Hue Tolerance:").grid(row=5, column=0, sticky="w", pady=(5, 2))
        self.cloak_h_tol = tk.IntVar(value=15)
        self.cloak_h_scale = ttk.Scale(self.tab_cloak, from_=5, to_=40, variable=self.cloak_h_tol, orient="horizontal", style="Horizontal.TScale", command=self.recalculate_hsv_ranges)
        self.cloak_h_scale.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        
        ttk.Label(self.tab_cloak, text="Sat/Val Min Bounds:").grid(row=7, column=0, sticky="w", pady=(5, 2))
        self.cloak_sv_min = tk.IntVar(value=40)
        self.cloak_sv_scale = ttk.Scale(self.tab_cloak, from_=10, to_=120, variable=self.cloak_sv_min, orient="horizontal", style="Horizontal.TScale", command=self.recalculate_hsv_ranges)
        self.cloak_sv_scale.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(0, 5))

        # ------------------ TAB 3: GHOST TRAIL (TEMPORAL) ------------------
        self.tab_trail.columnconfigure(0, weight=1)
        ttk.Label(self.tab_trail, text="Blends camera frames over time\nto create moving trails / motion blur.").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        
        ttk.Label(self.tab_trail, text="Ghost Trail Length:").grid(row=1, column=0, sticky="w", pady=(5, 2))
        # decay_rate in engine. Lower means longer trail, higher means shorter.
        # We present it as "Trail Length" (inverted slider).
        # We store trail_val in tk.DoubleVar (from 1 to 99, maps to decay_rate = 1.0 - val/100)
        self.trail_val = tk.DoubleVar(value=80.0)
        self.trail_scale = ttk.Scale(self.tab_trail, from_=10, to_=98, variable=self.trail_val, orient="horizontal", style="Horizontal.TScale")
        self.trail_scale.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        
        ttk.Label(self.tab_trail, text="Adjust: Slide right for longer trail decay.", foreground="#888888", font=("Segoe UI", 9)).grid(row=3, column=0, columnspan=2, sticky="w")

        # ------------------ TAB 4: MOTION MASK (BACKGROUND SUBTRACTION) ------------------
        self.tab_sub.columnconfigure(0, weight=1)
        ttk.Label(self.tab_sub, text="Invisibility via Background Subtraction\n(No AI required, works on all environments).").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        
        ttk.Label(self.tab_sub, text="Ghost Transparency:").grid(row=1, column=0, sticky="w", pady=(5, 2))
        self.sub_alpha_val = tk.DoubleVar(value=0.0)
        self.sub_alpha_scale = ttk.Scale(self.tab_sub, from_=0.0, to_=1.0, variable=self.sub_alpha_val, orient="horizontal", style="Horizontal.TScale")
        self.sub_alpha_scale.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        
        ttk.Label(self.tab_sub, text="Motion Sensitivity:").grid(row=3, column=0, sticky="w", pady=(5, 2))
        self.sub_sens_val = tk.IntVar(value=25)
        self.sub_sens_scale = ttk.Scale(self.tab_sub, from_=10, to_=80, variable=self.sub_sens_val, orient="horizontal", style="Horizontal.TScale")
        self.sub_sens_scale.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 10))

        # ------------------ TAB 5: TIME FREEZE (CLONE OVERLAY) ------------------
        self.tab_freeze.columnconfigure(0, weight=1)
        ttk.Label(self.tab_freeze, text="Freeze a copy of your ghost in place\nand walk around/through yourself!").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        
        self.freeze_btn = ttk.Button(self.tab_freeze, text="Freeze Current Ghost", style="TButton", command=self.capture_freeze)
        self.freeze_btn.grid(row=1, column=0, columnspan=2, pady=5, sticky="ew")
        
        self.clear_freeze_btn = ttk.Button(self.tab_freeze, text="Clear Frozen Ghost", style="TButton", command=self.clear_freeze)
        self.clear_freeze_btn.grid(row=2, column=0, columnspan=2, pady=5, sticky="ew")
        
        ttk.Label(self.tab_freeze, text="Frozen Clone Transparency:").grid(row=3, column=0, sticky="w", pady=(10, 2))
        self.freeze_alpha_val = tk.DoubleVar(value=0.5)
        self.freeze_scale = ttk.Scale(self.tab_freeze, from_=0.1, to_=1.0, variable=self.freeze_alpha_val, orient="horizontal", style="Horizontal.TScale")
        self.freeze_scale.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        
        self.freeze_status_lbl = ttk.Label(self.tab_freeze, text="Clone Status: Not Frozen", foreground="#888888", font=("Segoe UI", 9))
        self.freeze_status_lbl.grid(row=5, column=0, columnspan=2, sticky="w", pady=2)

        # ------------------ ACTIONS (BOTTOM SIDEBAR) ------------------
        action_card = ttk.Frame(sidebar, style="Card.TFrame", padding=10)
        action_card.grid(row=4, column=0, pady=10, sticky="ew")
        action_card.columnconfigure(0, weight=1)
        
        self.save_btn = ttk.Button(action_card, text="Save Screenshot", style="Accent.TButton", command=self.save_screenshot)
        self.save_btn.grid(row=0, column=0, sticky="ew", pady=5)
        
        self.reset_btn = ttk.Button(action_card, text="Reset Engine Settings", style="TButton", command=self.reset_settings)
        self.reset_btn.grid(row=1, column=0, sticky="ew", pady=5)

        # Developer Credit Info
        cred_lbl = ttk.Label(sidebar, text="Built with Python, OpenCV, and MediaPipe", style="Status.TLabel")
        cred_lbl.grid(row=5, column=0, pady=(20, 0), sticky="w")

        # ----------------------------------------------------
        # VIDEO FEED PANEL (RIGHT)
        # ----------------------------------------------------
        feed_panel = tk.Frame(self.root, bg="#121214", bd=0)
        feed_panel.grid(row=0, column=1, sticky="nsew", padx=15, pady=15)
        feed_panel.columnconfigure(0, weight=1)
        feed_panel.rowconfigure(0, weight=1)

        # Video Canvas
        self.canvas = tk.Canvas(feed_panel, bg="#1a1a1e", bd=0, highlightthickness=1, highlightbackground="#333333")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        # Status Bar (Bottom)
        self.status_bar = ttk.Label(self.root, text="Engine Status: Idle", style="Status.TLabel", padding=5)
        self.status_bar.grid(row=1, column=0, columnspan=2, sticky="ew")

    def on_gesture_toggle(self):
        if self.enable_gestures_var.get():
            if not MEDIAPIPE_AVAILABLE or not self.hand_controller.available:
                messagebox.showwarning(
                    "Gestures Unavailable",
                    "Hand Gestures Control requires MediaPipe.\nPlease setup Python 3.12 environment as described in the README."
                )
                self.enable_gestures_var.set(False)
            else:
                self.status_bar.config(text="Status: Hand gestures enabled! Use thumbs-up, fist, pinches, and finger counts.")

    def detect_cameras(self):
        """Attempts to discover active camera indices on the system."""
        valid_cams = []
        for i in range(3):
            temp_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
            if temp_cap.isOpened():
                ret, _ = temp_cap.read()
                if ret:
                    valid_cams.append(str(i))
                temp_cap.release()
        
        if valid_cams:
            self.cam_combo["values"] = valid_cams
            self.cam_combo.current(0)
            self.camera_idx = int(valid_cams[0])
        else:
            self.cam_combo["values"] = ["0"]
            self.cam_combo.current(0)
            self.camera_idx = 0
            self.status_bar.config(text="Status: Warning - No camera detected. Will try index 0.")

    def start_webcam(self):
        """Starts the CV2 camera capture stream."""
        if self.cap is not None:
            self.cap.release()
        
        # Use CAP_DSHOW on Windows for faster initialization, fallback to default
        if os.name == 'nt':
            self.cap = cv2.VideoCapture(self.camera_idx, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.camera_idx)

        # Configure standard resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not self.cap.isOpened():
            self.is_running = False
            self.status_bar.config(text="Status: Error - Could not open webcam source.")
            self.show_placeholder("Webcam Unavailable\nCheck connection and selection.")
            return

        self.is_running = True
        self.status_bar.config(text=f"Engine Status: Active (Cam Index {self.camera_idx})")
        # Start frame update loop
        self.update_loop()

    def change_camera(self, event=None):
        self.camera_idx = int(self.cam_combo.get())
        self.is_running = False
        self.status_bar.config(text="Status: Changing camera source...")
        self.root.after(100, self.start_webcam)

    def capture_background(self):
        """Captures a snapshot frame to serve as reference background."""
        if self.cap is None or not self.is_running:
            messagebox.showerror("Error", "Webcam is not running!")
            return
            
        ret, frame = self.cap.read()
        if ret:
            # Let's accumulate a few frames to get a clean background without noise
            bg_accumulator = frame.astype(np.float32)
            for _ in range(9):
                ret, f = self.cap.read()
                if ret:
                    cv2.accumulateWeighted(f, bg_accumulator, 0.5)
            
            self.background_frame = cv2.convertScaleAbs(bg_accumulator)
            self.bg_status_lbl.config(text="Background: Captured successfully!", foreground="#00adb5")
            self.status_bar.config(text="Status: Reference background captured.")
            
            # Briefly flash the button color to indicate success
            self.cap_bg_btn.config(text="SUCCESS!")
            self.root.after(800, lambda: self.cap_bg_btn.config(text="Capture Background"))
        else:
            messagebox.showerror("Error", "Failed to capture background frame from camera.")

    def capture_freeze(self):
        """Freezes the current segmented person to overlay as a static clone."""
        if self.raw_frame is None:
            messagebox.showerror("Error", "No camera stream to freeze!")
            return
        
        # Decide which mask to freeze based on current selected tab
        selected_tab = self.notebook.index("current")
        mask = None
        
        if selected_tab == 0 and MEDIAPIPE_AVAILABLE: # AI Invisibility
            mask = self.segmenter.get_mask(self.raw_frame)
        elif selected_tab == 1: # Color Cloak
            # Generate the cloak mask
            hsv = cv2.cvtColor(self.raw_frame, cv2.COLOR_BGR2HSV)
            mask_bin = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
            # Soften and convert to float
            mask = cv2.GaussianBlur(mask_bin, (15, 15), 0).astype(np.float32) / 255.0
        elif selected_tab == 3: # Motion Mask (Background Subtraction)
            if self.background_frame is not None:
                diff = cv2.absdiff(self.raw_frame, self.background_frame)
                gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
                _, mask_bin = cv2.threshold(gray_diff, self.sub_sens_val.get(), 255, cv2.THRESH_BINARY)
                mask = cv2.GaussianBlur(mask_bin, (21, 21), 0).astype(np.float32) / 255.0

        self.engine.capture_freeze(self.raw_frame, mask)
        self.freeze_status_lbl.config(text="Clone Status: Frozen (Active in Time Freeze tab)", foreground="#00adb5")
        self.status_bar.config(text="Status: Ghost clone captured.")

    def clear_freeze(self):
        self.engine.clear_freeze()
        self.freeze_status_lbl.config(text="Clone Status: Not Frozen", foreground="#888888")
        self.status_bar.config(text="Status: Ghost clone cleared.")

    def on_canvas_click(self, event):
        """Canvas click handler to sample color for the color cloak."""
        if self.raw_frame is None:
            return

        # Find which tab is active. We only sample if Color Cloak tab is selected
        if self.notebook.index("current") != 1:
            return

        # Get canvas size
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        # Get frame size
        frame_h, frame_w = self.raw_frame.shape[:2]
        
        # Calculate scaling ratios
        scale_x = frame_w / canvas_w
        scale_y = frame_h / canvas_h
        
        # Map click coordinates back to frame coordinates
        frame_x = int(event.x * scale_x)
        frame_y = int(event.y * scale_y)
        
        # Clamp to bounds
        frame_x = max(0, min(frame_x, frame_w - 1))
        frame_y = max(0, min(frame_y, frame_h - 1))
        
        # Sample BGR pixel at that coordinate
        sampled_bgr = self.raw_frame[frame_y, frame_x]
        
        # Convert pixel to HSV
        pixel_bgr = np.uint8([[sampled_bgr]])
        pixel_hsv = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = pixel_hsv
        
        # Update bounds using tolerances
        h_tol = self.cloak_h_tol.get()
        sv_min = self.cloak_sv_min.get()
        
        self.hsv_lower = np.array([max(0, h - h_tol), max(sv_min, s - 60), max(sv_min, v - 60)])
        self.hsv_upper = np.array([min(180, h + h_tol), 255, 255])
        
        # Update UI label and colors box
        self.color_lbl.config(text=f"Target HSV: {self.hsv_lower} to {self.hsv_upper}")
        
        # Update the background color of the preview frame box in UI
        # Convert BGR to Hex
        rgb_color = (sampled_bgr[2], sampled_bgr[1], sampled_bgr[0])
        hex_color = '#%02x%02x%02x' % rgb_color
        self.color_box_frame.configure(bg=hex_color)
        
        # Trigger screen flash overlay feedback
        self.sampling_feedback_time = time.time()
        self.sampling_feedback_msg = f"Sampled HSV: {pixel_hsv}"
        self.status_bar.config(text=f"Sampled Cloak Color: HSV({h}, {s}, {v})")

    def recalculate_hsv_ranges(self, event=None):
        """Recalculate HSV bounds when sliders are adjusted manually."""
        # Find the center color from current lower and upper average
        h_center = (int(self.hsv_lower[0]) + int(self.hsv_upper[0])) // 2
        
        h_tol = self.cloak_h_tol.get()
        sv_min = self.cloak_sv_min.get()
        
        self.hsv_lower = np.array([max(0, h_center - h_tol), sv_min, sv_min])
        self.hsv_upper = np.array([min(180, h_center + h_tol), 255, 255])
        
        self.color_lbl.config(text=f"Target HSV: {self.hsv_lower} to {self.hsv_upper}")

    def save_screenshot(self):
        """Saves a high-res image of the current processed frame."""
        if self.processed_frame is None:
            messagebox.showerror("Error", "No frame available to save!")
            return
            
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("All Files", "*.*")],
            title="Save Ghost Effect Screenshot"
        )
        if file_path:
            try:
                cv2.imwrite(file_path, self.processed_frame)
                self.status_bar.config(text=f"Screenshot saved to: {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {e}")

    def reset_settings(self):
        """Resets sliders and engines back to default configurations."""
        if MEDIAPIPE_AVAILABLE:
            self.ai_alpha_val.set(0.0)
            self.ai_thresh_val.set(0.15)
        self.cloak_alpha_val.set(0.0)
        self.cloak_h_tol.set(15)
        self.cloak_sv_min.set(40)
        self.trail_val.set(80.0)
        self.sub_alpha_val.set(0.0)
        self.sub_sens_val.set(25)
        self.freeze_alpha_val.set(0.5)
        
        self.hsv_lower = np.array([35, 40, 40])
        self.hsv_upper = np.array([85, 255, 255])
        self.color_lbl.config(text="Target HSV: [35, 40, 40] to [85, 255, 255]")
        self.color_box_frame.configure(bg="#00ff00")
        
        self.background_frame = None
        self.bg_status_lbl.config(text="Background: Empty (Step out of frame and click)", foreground="#ff2e63")
        
        self.engine.clear_freeze()
        self.engine.accumulator = None
        self.freeze_status_lbl.config(text="Clone Status: Not Frozen", foreground="#888888")
        self.status_bar.config(text="Status: Settings and captured background reset to defaults.")

    def show_placeholder(self, message):
        """Draws a placeholder screen on the canvas when video is unavailable."""
        self.canvas.delete("all")
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 10: canvas_w = 640
        if canvas_h < 10: canvas_h = 480
        
        # Dark grid background
        self.canvas.create_rectangle(0, 0, canvas_w, canvas_h, fill="#1a1a1e", outline="")
        self.canvas.create_text(
            canvas_w // 2, canvas_h // 2,
            text=message,
            fill="#888888",
            font=("Segoe UI", 14, "bold"),
            justify="center"
        )

    def update_loop(self):
        """Main rendering loop processing frames and posting to canvas."""
        if not self.is_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.show_placeholder("Video Stream Interrupted\nReconnecting...")
            self.root.after(1000, self.start_webcam)
            return

        # Keep a copy of raw frame
        self.raw_frame = frame.copy()
        h, w = frame.shape[:2]

        # Process hand gestures if enabled
        active_gesture = None
        gesture_msg = ""
        if self.enable_gestures_var.get() and MEDIAPIPE_AVAILABLE and self.hand_controller.available:
            landmarks, gesture, pinch_val = self.hand_controller.process_frame(frame)
            if landmarks is not None:
                # Draw hand landmarks
                frame = self.hand_controller.draw_landmarks(frame, landmarks)
                active_gesture = gesture
                
                # 1. Slider controls (Pinch)
                # Map pinch_val directly to active tab's transparency slider
                selected_tab = self.notebook.index("current")
                if active_gesture == "Pinch" or active_gesture in ["1 Finger", "2 Fingers", "3 Fingers", "4 Fingers", "5 Fingers (Palm)"]:
                    if selected_tab == 0 and MEDIAPIPE_AVAILABLE:
                        self.ai_alpha_val.set(pinch_val)
                    elif selected_tab == 1:
                        self.cloak_alpha_val.set(pinch_val)
                    elif selected_tab == 3:
                        self.sub_alpha_val.set(pinch_val)
                    elif selected_tab == 4:
                        self.freeze_alpha_val.set(pinch_val)
                    gesture_msg = f"Adjusting Transparency: {int(pinch_val * 100)}%"

                # 2. Tab switches (Fingers count)
                # 1 Finger = AI Invis, 2 Fingers = Cloak, 3 Fingers = Trail, 4 Fingers = Motion, 5 Fingers = Freeze
                tab_mapping = {
                    "1 Finger": 0,
                    "2 Fingers": 1,
                    "3 Fingers": 2,
                    "4 Fingers": 3,
                    "5 Fingers (Palm)": 4
                }
                if active_gesture in tab_mapping:
                    target_tab = tab_mapping[active_gesture]
                    if target_tab != selected_tab and (time.time() - self.last_switch_tab_time > 1.5):
                        self.notebook.select(target_tab)
                        self.last_switch_tab_time = time.time()
                        self.status_bar.config(text=f"Status: Switched tab via gesture: {active_gesture}")
                    if not gesture_msg:
                        gesture_msg = f"Fingers Detected: {active_gesture}"

                # 3. Capture Background (Thumbs Up)
                if active_gesture == "Thumbs Up":
                    if self.gesture_bg_capture_start_time == 0:
                        self.gesture_bg_capture_start_time = time.time()
                    elapsed = time.time() - self.gesture_bg_capture_start_time
                    if elapsed > 1.5:
                        self.capture_background()
                        self.gesture_bg_capture_start_time = 0
                    else:
                        gesture_msg = f"Hold Thumbs Up to Capture BG ({int(elapsed / 1.5 * 100)}%)"
                else:
                    self.gesture_bg_capture_start_time = 0

                # 4. Freeze Clone (Fist)
                if active_gesture == "Fist" and selected_tab == 4:
                    if self.gesture_freeze_start_time == 0:
                        self.gesture_freeze_start_time = time.time()
                    elapsed = time.time() - self.gesture_freeze_start_time
                    if elapsed > 1.5:
                        self.capture_freeze()
                        self.gesture_freeze_start_time = 0
                    else:
                        gesture_msg = f"Hold Fist to Freeze Clone ({int(elapsed / 1.5 * 100)}%)"
                else:
                    self.gesture_freeze_start_time = 0

        # Process the frame based on the active tab
        selected_tab = self.notebook.index("current")
        self.processed_frame = frame.copy()
        
        background_warning = False

        if selected_tab == 0:  # AI INVISIBILITY
            if not MEDIAPIPE_AVAILABLE:
                # Disallowed, display warning instructions on frame
                self.processed_frame = frame.copy()
                cv2.putText(self.processed_frame, "AI Segmentation Unavailable on Python 3.13", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (99, 46, 255), 2, cv2.LINE_AA)
                cv2.putText(self.processed_frame, "Switch to Python 3.12 & install MediaPipe", (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                if self.background_frame is None:
                    background_warning = True
                else:
                    self.processed_frame, _ = self.engine.apply_ai_invisibility(
                        frame, self.background_frame, self.segmenter,
                        threshold=self.ai_thresh_val.get(),
                        alpha=self.ai_alpha_val.get()
                    )

        elif selected_tab == 1:  # COLOR CLOAK (CHROMA KEY)
            if self.background_frame is None:
                background_warning = True
            else:
                self.processed_frame, _ = self.engine.apply_color_cloak(
                    frame, self.background_frame, self.hsv_lower, self.hsv_upper,
                    alpha=self.cloak_alpha_val.get()
                )

        elif selected_tab == 2:  # GHOST TRAIL (TEMPORAL BLENDING)
            # Map trail slider (10 to 98) to decay rate (0.9 to 0.02)
            # slide 10 -> decay 0.9 (fast, short trail)
            # slide 98 -> decay 0.02 (slow, long trail)
            decay_rate = 1.0 - (self.trail_val.get() / 100.0)
            self.processed_frame = self.engine.apply_ghost_trail(frame, decay_rate=decay_rate)

        elif selected_tab == 3:  # MOTION MASK (BACKGROUND SUBTRACTION)
            if self.background_frame is None:
                background_warning = True
            else:
                self.processed_frame, _ = self.engine.apply_background_subtraction_invisibility(
                    frame, self.background_frame,
                    threshold_val=self.sub_sens_val.get(),
                    alpha=self.sub_alpha_val.get()
                )

        elif selected_tab == 4:  # TIME FREEZE (CLONE OVERLAY)
            if self.engine.frozen_person is None:
                self.processed_frame = frame.copy()
                cv2.putText(self.processed_frame, "No Frozen Clone. Click 'Freeze Current Ghost'", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 173, 181), 2, cv2.LINE_AA)
            else:
                self.processed_frame = self.engine.apply_time_freeze(
                    frame, alpha=self.freeze_alpha_val.get()
                )

        # Draw warnings or screen flashes
        if background_warning:
            cv2.putText(self.processed_frame, "BACKGROUND NOT CAPTURED", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (99, 46, 255), 2, cv2.LINE_AA)
            cv2.putText(self.processed_frame, "Step out of camera view & click 'Capture Background'", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw gesture status text
        if self.enable_gestures_var.get() and active_gesture:
            # Draw a small translucent status box at the top right
            cv2.rectangle(self.processed_frame, (w - 280, 10), (w - 10, 70), (30, 30, 36), -1)
            cv2.rectangle(self.processed_frame, (w - 280, 10), (w - 10, 70), (0, 173, 181), 1) # Cyan border
            
            # Print gesture name
            cv2.putText(self.processed_frame, f"Gesture: {active_gesture}", (w - 270, 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Print gesture action message
            if gesture_msg:
                cv2.putText(self.processed_frame, gesture_msg, (w - 270, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 173, 181), 1, cv2.LINE_AA)

        # Display interactive click feedback overlay
        if time.time() - self.sampling_feedback_time < 1.5:
            # Draw a overlay bar or text
            cv2.rectangle(self.processed_frame, (10, h - 35), (w - 10, h - 10), (0, 0, 0), -1)
            cv2.putText(self.processed_frame, self.sampling_feedback_msg, (20, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 173, 181), 1, cv2.LINE_AA)

        # Render processed frame to canvas
        self.render_to_canvas(self.processed_frame)

        # Loop frame update
        self.root.after(15, self.update_loop)

    def render_to_canvas(self, frame):
        """Converts BGR numpy image to Tk Image and draws it on Canvas."""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get canvas size
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        if canvas_w < 10 or canvas_h < 10:
            canvas_w, canvas_h = 640, 480

        # Resize image to fit canvas while maintaining aspect ratio
        img_h, img_w = rgb_frame.shape[:2]
        
        # Calculate aspect scaling
        scale = min(canvas_w / img_w, canvas_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        
        if new_w > 0 and new_h > 0:
            rgb_frame = cv2.resize(rgb_frame, (new_w, new_h))
            
        pil_img = Image.fromarray(rgb_frame)
        self.img_tk = ImageTk.PhotoImage(image=pil_img)
        
        # Clear canvas and draw scaled image centered
        self.canvas.delete("all")
        dx = (canvas_w - new_w) // 2
        dy = (canvas_h - new_h) // 2
        self.canvas.create_image(dx, dy, anchor=tk.NW, image=self.img_tk)

    def cleanup(self):
        """Cleans up webcam and windows upon exit."""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = GhostInvisibilityApp(root)
    # Register window close protocol handler
    root.protocol("WM_DELETE_WINDOW", app.cleanup)
    root.mainloop()
