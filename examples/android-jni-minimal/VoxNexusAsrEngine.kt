// examples/android-jni-minimal/VoxNexusAsrEngine.kt
//
// Copyright (c) 2026 VoxNexus
// Licensed under the Apache License, Version 2.0

package ai.voxnexus.asr

class VoxNexusAsrEngine(modelDir: String, numThreads: Int = 2) : AutoCloseable {
    companion object {
        init {
            // When linking shared libraries (default), load MNN + sherpa-mnn-c-api first:
            try {
                System.loadLibrary("MNN")
                System.loadLibrary("sherpa-mnn-c-api")
            } catch (_: UnsatisfiedLinkError) {
                // Ignored when VOXNEXUS_ANDROID_USE_STATIC=ON embeds everything in voxnexus_asr_jni
            }
            System.loadLibrary("voxnexus_asr_jni")
        }
    }

    private var handle: Long = nativeCreate(modelDir, numThreads)

    init {
        require(handle != 0L) {
            "Failed to initialize VoxNexus-sherpa-mnn from modelDir=$modelDir"
        }
    }

    /** Streaming chunk step: pass 16 kHz normalized PCM float samples in [-1, 1]. */
    fun acceptChunk(samples: FloatArray, isLast: Boolean = false): String =
        nativeAcceptWaveform(handle, samples, isLast)

    /** One-shot offline transcription using the exact same streaming MNN model directory. */
    fun transcribeOffline(samples: FloatArray): String {
        nativeReset(handle)
        val text = nativeAcceptWaveform(handle, samples, true)
        nativeReset(handle)
        return text.trim()
    }

    fun reset() = nativeReset(handle)

    override fun close() {
        if (handle != 0L) {
            nativeDestroy(handle)
            handle = 0L
        }
    }

    private external fun nativeCreate(modelDir: String, numThreads: Int): Long
    private external fun nativeAcceptWaveform(ptr: Long, samples: FloatArray, isLast: Boolean): String
    private external fun nativeReset(ptr: Long)
    private external fun nativeDestroy(ptr: Long)
}
