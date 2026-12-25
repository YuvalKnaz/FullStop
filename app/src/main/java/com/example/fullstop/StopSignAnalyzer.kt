package com.example.fullstop

import android.graphics.Bitmap
import android.util.Log
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import org.opencv.videoio.VideoCapture
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

enum class AnalysisResult {
    LEGAL_STOP,
    VIOLATION,
    NEVER_SAW_SIGN,
    ERROR
}

data class AnalysisReport(
    val result: AnalysisResult,
    val lowestSpeed: Double,
    val stopCounter: Int,
    val framesProcessed: Int
)

private data class DetectionBox(
    val rect: Rect,
    val confidence: Float
)

class StopSignAnalyzer(private val interpreter: Interpreter) {

    private val SOFT_SPEED_THRESHOLD = 0.35
    private val MIN_STOP_FRAMES = 30
    private val HARD_STOP_THRESHOLD = 0.06
    private val SCANNING_SKIP = 3
    private val TRACKING_SKIP = 1
    private val CONF_THRESHOLD = 0.4f

    private val YOLO_SIZE = 640
    private val inputShape = interpreter.getInputTensor(0).shape()
    private val isNCHW = (inputShape.size == 4 && inputShape[1] == 3)

    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * YOLO_SIZE * YOLO_SIZE * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }

    // Reusable Bitmap to prevent memory overhead
    private val previewBitmap: Bitmap = Bitmap.createBitmap(640, 360, Bitmap.Config.ARGB_8888)

    fun analyze(
        videoPath: String,
        onProgress: (frame: Int, speed: Double, tracking: Boolean, preview: Bitmap) -> Unit
    ): AnalysisReport {
        val cap = VideoCapture(videoPath)
        if (!cap.isOpened) {
            Log.e("FullStopYOLO", "Failed to open video at: $videoPath")
            return AnalysisReport(AnalysisResult.ERROR, 0.0, 0, 0)
        }

        val frame = Mat()
        val displayFrame = Mat()
        val rgbPreview = Mat()
        val yoloFrame = Mat()
        val rgbYolo = Mat()
        val gray = Mat()
        var prevGray: Mat? = null

        var stopCounter = 0
        var didStop = false
        var violationAlert = false
        var isTrackingMode = false
        var everSawSign = false
        var framesSinceLastSign = 0
        var frameTotalCount = 0
        var lowestSpeedInSequence = 100.0
        var lastDetection: DetectionBox? = null

        try {
            while (cap.read(frame)) {
                if (frame.empty()) break
                frameTotalCount++

                val currentSkip = if (isTrackingMode) TRACKING_SKIP else SCANNING_SKIP
                if (frameTotalCount % currentSkip != 0) continue

                Imgproc.resize(frame, displayFrame, Size(640.0, 360.0))

                val runYolo = !(isTrackingMode && frameTotalCount % 3 != 0)
                var signInFrame = false

                if (runYolo) {
                    val detection = runYoloDetection(displayFrame, yoloFrame, rgbYolo)
                    if (detection != null) {
                        signInFrame = true
                        everSawSign = true
                        framesSinceLastSign = 0
                        lastDetection = detection
                        if (!isTrackingMode) {
                            isTrackingMode = true
                            prevGray?.release()
                            prevGray = null
                            stopCounter = 0
                            lowestSpeedInSequence = 100.0
                        }
                    } else {
                        lastDetection = null
                        if (isTrackingMode) {
                            framesSinceLastSign++
                        }
                    }
                }

                var currentSpeed = 99.0
                val height = displayFrame.rows()
                val width = displayFrame.cols()
                val roiTop = (height * 0.45).toInt()
                val roiBottom = (height * 0.70).toInt()
                val roiRect = Rect(0, roiTop, width, roiBottom - roiTop)

                if (isTrackingMode) {
                    Imgproc.cvtColor(displayFrame, gray, Imgproc.COLOR_BGR2GRAY)
                    val roiGray = Mat(gray, roiRect)

                    if (prevGray != null) {
                        val flow = Mat()
                        Video.calcOpticalFlowFarneback(
                            prevGray, roiGray, flow,
                            0.5, 3, 15, 3, 5, 1.2, 0
                        )

                        val channels = ArrayList<Mat>(2)
                        Core.split(flow, channels)
                        val magnitude = Mat()
                        val angle = Mat()
                        Core.cartToPolar(channels[0], channels[1], magnitude, angle)

                        currentSpeed = Core.mean(magnitude).`val`[0]

                        channels[0].release()
                        channels[1].release()
                        magnitude.release()
                        angle.release()
                        flow.release()

                        if (currentSpeed < lowestSpeedInSequence) {
                            lowestSpeedInSequence = currentSpeed
                        }

                        if (currentSpeed < SOFT_SPEED_THRESHOLD) {
                            stopCounter++
                        } else {
                            stopCounter = 0
                        }

                        if (stopCounter > MIN_STOP_FRAMES && lowestSpeedInSequence < HARD_STOP_THRESHOLD) {
                            didStop = true
                            violationAlert = false
                        }

                        if (!signInFrame && framesSinceLastSign > 80 && !didStop) {
                            violationAlert = true
                        }
                    }

                    prevGray?.release()
                    prevGray = roiGray.clone()
                    roiGray.release()
                }

                // Draw overlays on frame
                lastDetection?.let { det ->
                    Imgproc.rectangle(displayFrame, det.rect, Scalar(255.0, 0.0, 255.0), 3)
                    val label = String.format("STOP %.2f", det.confidence)
                    Imgproc.putText(
                        displayFrame, label,
                        Point(det.rect.x.toDouble(), (det.rect.y - 8).coerceAtLeast(16).toDouble()),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255.0, 0.0, 255.0), 2
                    )
                }

                if (isTrackingMode) {
                    val roiColor = if (didStop) Scalar(0.0, 255.0, 0.0) else Scalar(255.0, 255.0, 0.0)
                    Imgproc.rectangle(displayFrame, roiRect, roiColor, 2)

                    val hudText = String.format(
                        "Spd: %.2f | Low: %.2f | StopF: %d",
                        currentSpeed, lowestSpeedInSequence, stopCounter
                    )
                    Imgproc.putText(
                        displayFrame, hudText,
                        Point(12.0, 28.0),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.65, Scalar(0.0, 255.0, 255.0), 2
                    )
                } else {
                    Imgproc.putText(
                        displayFrame, "SCANNING...",
                        Point(12.0, 28.0),
                        Imgproc.FONT_HERSHEY_SIMPLEX, 0.65, Scalar(255.0, 255.0, 255.0), 2
                    )
                }

                Imgproc.cvtColor(displayFrame, rgbPreview, Imgproc.COLOR_BGR2RGB)
                Utils.matToBitmap(rgbPreview, previewBitmap)
                onProgress(frameTotalCount, currentSpeed, isTrackingMode, previewBitmap)

                if (didStop || violationAlert) break
            }
        } finally {
            cap.release()
            frame.release()
            displayFrame.release()
            rgbPreview.release()
            yoloFrame.release()
            rgbYolo.release()
            gray.release()
            prevGray?.release()
        }

        val finalResult = when {
            didStop -> AnalysisResult.LEGAL_STOP
            everSawSign -> AnalysisResult.VIOLATION
            else -> AnalysisResult.NEVER_SAW_SIGN
        }

        return AnalysisReport(finalResult, lowestSpeedInSequence, stopCounter, frameTotalCount)
    }

    private fun runYoloDetection(bgrFrame: Mat, resized: Mat, rgb: Mat): DetectionBox? {
        Imgproc.resize(bgrFrame, resized, Size(YOLO_SIZE.toDouble(), YOLO_SIZE.toDouble()))
        Imgproc.cvtColor(resized, rgb, Imgproc.COLOR_BGR2RGB)

        val pixels = ByteArray(YOLO_SIZE * YOLO_SIZE * 3)
        rgb.get(0, 0, pixels)

        inputBuffer.rewind()
        if (isNCHW) {
            val planeSize = YOLO_SIZE * YOLO_SIZE
            for (c in 0..2) {
                for (i in 0 until planeSize) {
                    val v = pixels[i * 3 + c].toInt() and 0xFF
                    inputBuffer.putFloat(v / 255.0f)
                }
            }
        } else {
            for (i in pixels.indices) {
                val v = pixels[i].toInt() and 0xFF
                inputBuffer.putFloat(v / 255.0f)
            }
        }

        val outputShape = interpreter.getOutputTensor(0).shape()
        val rows = outputShape[1]
        val cols = outputShape[2]
        val output = Array(1) { Array(rows) { FloatArray(cols) } }

        interpreter.run(inputBuffer, output)

        var maxConf = 0.0f
        var bestCol = -1
        for (c in 0 until cols) {
            for (r in 4 until rows) {
                val conf = output[0][r][c]
                if (conf > maxConf) {
                    maxConf = conf
                    bestCol = c
                }
            }
        }

        if (maxConf >= CONF_THRESHOLD && bestCol >= 0) {
            val cx = output[0][0][bestCol]
            val cy = output[0][1][bestCol]
            val bw = output[0][2][bestCol]
            val bh = output[0][3][bestCol]

            val isNormalized = (bw <= 2.0f && bh <= 2.0f)
            val scaleX = if (isNormalized) bgrFrame.cols().toFloat() else (bgrFrame.cols().toFloat() / YOLO_SIZE)
            val scaleY = if (isNormalized) bgrFrame.rows().toFloat() else (bgrFrame.rows().toFloat() / YOLO_SIZE)

            val x1 = ((cx - bw / 2f) * scaleX).toInt().coerceIn(0, bgrFrame.cols() - 1)
            val y1 = ((cy - bh / 2f) * scaleY).toInt().coerceIn(0, bgrFrame.rows() - 1)
            val x2 = ((cx + bw / 2f) * scaleX).toInt().coerceIn(x1 + 1, bgrFrame.cols())
            val y2 = ((cy + bh / 2f) * scaleY).toInt().coerceIn(y1 + 1, bgrFrame.rows())

            return DetectionBox(Rect(x1, y1, x2 - x1, y2 - y1), maxConf)
        }
        return null
    }
}