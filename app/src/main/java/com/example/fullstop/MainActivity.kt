package com.example.fullstop

import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import org.opencv.android.OpenCVLoader
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class MainActivity : AppCompatActivity() {

    private lateinit var tvBadge: TextView
    private lateinit var ivPreview: ImageView
    private lateinit var tvStatus: TextView
    private lateinit var tvDetails: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var btnSelectVideo: MaterialButton
    private lateinit var btnAnalyze: MaterialButton

    private var selectedVideoUri: Uri? = null
    private var tfliteInterpreter: Interpreter? = null

    private val pickVideoLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            selectedVideoUri = uri
            ivPreview.visibility = View.GONE
            tvBadge.text = "VIDEO LOADED"
            tvStatus.text = "Video selected successfully"
            tvDetails.text = "Tap 'Start Analysis' to run live detection"
            btnAnalyze.isEnabled = true
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvBadge = findViewById(R.id.tvBadge)
        ivPreview = findViewById(R.id.ivPreview)
        tvStatus = findViewById(R.id.tvStatus)
        tvDetails = findViewById(R.id.tvDetails)
        progressBar = findViewById(R.id.progressBar)
        btnSelectVideo = findViewById(R.id.btnSelectVideo)
        btnAnalyze = findViewById(R.id.btnAnalyze)

        if (!OpenCVLoader.initLocal()) {
            Toast.makeText(this, "Failed to initialize OpenCV", Toast.LENGTH_LONG).show()
        }

        try {
            tfliteInterpreter = Interpreter(loadModelFile("best.tflite"))
        } catch (e: Exception) {
            tvStatus.text = "Failed to load model"
            tvDetails.text = e.message ?: "Check that best.tflite is inside the assets folder"
        }

        btnSelectVideo.setOnClickListener {
            pickVideoLauncher.launch("video/*")
        }

        btnAnalyze.setOnClickListener {
            val uri = selectedVideoUri ?: return@setOnClickListener
            prepareVideoForAnalysis(uri)
        }
    }

    private fun prepareVideoForAnalysis(uri: Uri) {
        val interpreter = tfliteInterpreter ?: run {
            Toast.makeText(this, "Model is not loaded yet", Toast.LENGTH_SHORT).show()
            return
        }

        progressBar.visibility = View.VISIBLE
        ivPreview.visibility = View.VISIBLE
        btnAnalyze.isEnabled = false
        btnSelectVideo.isEnabled = false
        tvBadge.text = "ANALYZING"
        tvStatus.text = "Processing video on-device..."

        Thread {
            val tempFile = copyUriToCache(uri)
            if (tempFile == null || !tempFile.exists()) {
                runOnUiThread {
                    progressBar.visibility = View.GONE
                    tvBadge.text = "ERROR"
                    tvStatus.text = "Could not read video file"
                    btnAnalyze.isEnabled = true
                    btnSelectVideo.isEnabled = true
                }
                return@Thread
            }

            val analyzer = StopSignAnalyzer(interpreter)
            val report = analyzer.analyze(tempFile.absolutePath) { frame, speed, tracking, preview ->
                runOnUiThread {
                    ivPreview.setImageBitmap(preview)
                    val speedText = if (tracking) String.format(" | Speed: %.2f", speed) else ""
                    tvDetails.text = "Frame $frame$speedText"
                }
            }

            runOnUiThread {
                progressBar.visibility = View.GONE
                btnAnalyze.isEnabled = true
                btnSelectVideo.isEnabled = true

                when (report.result) {
                    AnalysisResult.LEGAL_STOP -> {
                        tvBadge.text = "LEGAL STOP"
                        tvStatus.text = "Full legal stop detected!"
                        tvDetails.text = String.format(
                            "Lowest speed: %.2f | Stop frames: %d",
                            report.lowestSpeed, report.stopCounter
                        )
                    }
                    AnalysisResult.VIOLATION -> {
                        tvBadge.text = "VIOLATION"
                        tvStatus.text = "Stop sign violation detected"
                        tvDetails.text = String.format(
                            "Lowest speed: %.2f | Frames analyzed: %d",
                            report.lowestSpeed, report.framesProcessed
                        )
                    }
                    AnalysisResult.NEVER_SAW_SIGN -> {
                        tvBadge.text = "NO SIGN"
                        tvStatus.text = "No stop sign detected in video"
                        tvDetails.text = "Frames analyzed: ${report.framesProcessed}"
                    }
                    AnalysisResult.ERROR -> {
                        tvBadge.text = "ERROR"
                        tvStatus.text = "Error opening video"
                        tvDetails.text = "Format may not be supported by OpenCV"
                    }
                }
            }
        }.start()
    }

    private fun loadModelFile(modelName: String): MappedByteBuffer {
        val fileDescriptor = assets.openFd(modelName)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    private fun copyUriToCache(uri: Uri): File? {
        return try {
            val tempFile = File(cacheDir, "input_video.mp4")
            contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(tempFile).use { output ->
                    input.copyTo(output)
                }
            }
            tempFile
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        tfliteInterpreter?.close()
    }
}