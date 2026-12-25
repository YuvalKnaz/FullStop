# Full Stop (Android)

An on-device Android application that analyzes dashcam video files to detect stop signs and determine whether the vehicle came to a complete legal stop.

This project converts an earlier Python/YOLOv8 computer vision seminar project into a standalone mobile app with no server or internet dependency.

## How It Works

1. **Video Ingestion:** The user selects a video file from the device gallery. It is temporarily copied to the app cache (overwriting the previous file to save storage) so OpenCV `VideoCapture` can process it.
2. **Stop Sign Detection (YOLOv8 / TFLite):** Frames are evaluated using a custom-trained YOLOv8 model (`best.tflite`, ~11.7 MB, `640x640` input). The analyzer automatically detects whether the model expects `NCHW` (`[1, 3, 640, 640]`) or `NHWC` (`[1, 640, 640, 3]`) input formatting.
3. **Motion & Speed Estimation (Optical Flow):** Once a stop sign is detected, the app switches from scanning mode to tracking mode and applies OpenCV Farneback Optical Flow on a defined road Region of Interest (ROI) to estimate relative vehicle motion.
4. **Live On-Device Preview:** Frames are rendered in real time inside the app UI using a reusable `Bitmap`, overlaying the detection bounding box, confidence score, road ROI, and speed telemetry.
5. **Verdict:** Based on consecutive low-speed frames and minimum observed velocity, the app classifies the sequence as `LEGAL STOP`, `VIOLATION`, or `NO SIGN`.

## Tech Stack

- **Language:** Kotlin
- **UI:** XML / Material Design 3
- **ML Inference:** TensorFlow Lite (LiteRT)
- **Computer Vision:** OpenCV Android SDK (`4.10.0`)
- **Concurrency:** Background threading for video analysis with UI updates via `runOnUiThread`

## Project Structure

- `MainActivity.kt` — Handles gallery selection, OpenCV initialization, TFLite model loading, and live UI updates.
- `StopSignAnalyzer.kt` — Encapsulates video frame extraction, YOLOv8 preprocessing/inference, Farneback Optical Flow calculation, bounding-box/HUD rendering, and stop-compliance logic.
- `assets/best.tflite` — Exported YOLOv8 stop sign detection model.
- `res/layout/activity_main.xml` — Main dark-themed Material 3 interface with live preview card.

## Notes

- All processing runs locally on the device.
- Currently tested on Android (Samsung Galaxy S25 Ultra).
- The `16 KB` page-size alignment warning shown by Android Studio originates from the prebuilt native binaries in OpenCV `4.10.0` and TensorFlow Lite `2.16.1`. This does not affect local execution and can be resolved in future updates by upgrading to 16 KB-aligned releases (OpenCV 4.11+ and LiteRT).
