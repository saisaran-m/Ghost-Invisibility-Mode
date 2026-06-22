# Ghost / Invisibility Mode

A real-time computer vision application that implements an **Invisibility Cloak** and various **Ghost effects** using Python, OpenCV, and MediaPipe. The application features a clean, responsive dark-mode desktop interface built with Tkinter.

![Ghost Invisibility Application Mockup](https://raw.githubusercontent.com/google/mediapipe/master/docs/images/mobile/selfie_segmentation_android_gpu.gif) *(AI Selfie Segmentation Example)*

---

## Features

1. **AI Invisibility Mode**:
   - Uses **MediaPipe Selfie Segmentation** to detect your silhouette and dynamically replace you with the background.
   - Adjust the **Ghost Transparency** slider to look like a semi-transparent ghost, or go completely invisible.
2. **Color Cloak Mode (Chroma Key)**:
   - The classic "Harry Potter Invisibility Cloak" effect.
   - **Interactive Color Sampling**: Simply click anywhere on the live camera stream to target a specific colored cloth (e.g., a green blanket, red shirt, etc.) to make it invisible!
   - Adjustable Hue tolerance and Saturation/Value filters.
3. **Ghost Trail Mode**:
   - Accumulates and blends video frames over time.
   - Creates a trailing motion blur / "time-lapse ghost" effect as you move around.
4. **Motion Mask Mode (Background Subtraction)**:
   - Uses OpenCV background difference calculations to segment moving subjects and render them transparent. Runs on any version of Python without external AI frameworks.
5. **Time Freeze (Clone Overlay)**:
   - Freeze a snapshot of your ghost in place, step away, and walk "through" yourself!
   - Supports adjustable transparency for the frozen clone.

---

## System Requirements & Python Compatibility

This project is compatible with both Python 3.13 and Python 3.12 (or below).

### The Python 3.13 vs 3.12 MediaPipe Limitation
* **Python 3.13**: MediaPipe does not yet provide official precompiled wheels for Python 3.13 on Windows. 
  - *Our app is designed with a dynamic fallback:* if you run it on Python 3.13, the app starts successfully. All OpenCV-based modes (**Color Cloak**, **Ghost Trail**, **Motion Mask**, and **Time Freeze**) will work perfectly. Only the **AI Invisibility** tab will be disabled.
* **Python 3.12 (Recommended)**: Runs all features, including **AI Invisibility**, with zero limitations.

---

## Setup Instructions

### Option A: Complete AI Experience (Python 3.12 - Recommended)
If you only have Python 3.13 installed, you can easily install Python 3.12 side-by-side using Windows Package Manager (`winget`):

1. **Install Python 3.12**:
   ```bash
   winget install Python.Python.3.12
   ```
2. **Create a Virtual Environment** under Python 3.12:
   ```bash
   py -3.12 -m venv venv
   ```
3. **Activate the Environment**:
   ```bash
   venv\Scripts\activate
   ```
4. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
5. **Run the Application**:
   ```bash
   python app.py
   ```

### Option B: Quick Setup / OpenCV-Only (Python 3.13 Native)
If you prefer to run immediately on Python 3.13 without installing another version:

1. **Install Dependencies** (MediaPipe install will skip or error, which is fine):
   ```bash
   pip install opencv-python numpy pillow
   ```
2. **Run the Application**:
   ```bash
   python app.py
   ```

---

## How to Use

1. **Start the Application**: Run `python app.py` from your terminal.
2. **Select Camera**: Choose your web camera from the **Source** combobox if it does not automatically load.
3. **Capture Background**:
   - Step completely out of the camera's field of view.
   - Click the **Capture Background** button. The engine takes a clean reference snapshot of your room.
   - *This step is required for AI Invisibility, Color Cloak, and Motion Mask modes.*
4. **Interactive Color Sampling (Color Cloak Mode)**:
   - Go to the **Color Cloak** tab.
   - Click directly on your cloak/shirt in the video display.
   - The engine automatically samples the HSV values under your cursor and updates the cloak filter!
5. **Freeze Your Ghost (Time Freeze Mode)**:
   - Go to the **Time Freeze** tab.
   - Strike a pose and click **Freeze Current Ghost**.
   - Step out of the pose: your "ghost clone" remains frozen on screen while you move!
6. **Save Screenshot**:
   - Press the **Save Screenshot** button to capture and save the current filtered camera output to a PNG or JPG file.
