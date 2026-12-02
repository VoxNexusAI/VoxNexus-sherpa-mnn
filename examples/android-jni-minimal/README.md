# Minimal Android JNI Example (`examples/android-jni-minimal`)

Demonstrates integrating `VoxNexus-sherpa-mnn` into an Android app (`arm64-v8a` / `armeabi-v7a`) using either:
1. **Shared `.so` linking (default)**: Copy `libMNN.so` and `libsherpa-mnn-c-api.so` into `app/src/main/jniLibs/<abi>/` and link `voxnexus_asr_jni.cc` against them (`-DVOXNEXUS_ANDROID_USE_STATIC=OFF`).
2. **Single-library static `.a` linking**: Pass `-DVOXNEXUS_ANDROID_USE_STATIC=ON` so `libvoxnexus_asr_jni.so` statically links `libMNN.a` + `libsherpa-mnn-c-api.a` + frontend/decoder archives with zero external `.so` dependencies.

Both `arm64-v8a` and `armeabi-v7a` shared libraries are built with 16 KB ELF page alignment (`-Wl,-z,max-page-size=16384`) for Android 15+ compatibility.

## Gradle `externalNativeBuild` Snippet

```kotlin
android {
    defaultConfig {
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
        externalNativeBuild {
            cmake {
                arguments(
                    "-DANDROID_STL=c++_static",
                    "-DVOXNEXUS_ANDROID_SDK_DIR=${projectDir}/sdk/\${ANDROID_ABI}"
                )
            }
        }
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
        }
    }
}
```
