// sherpa-mnn/csrc/file-utils.h
//
// Copyright (c)  2022-2023  Xiaomi Corporation
// Modifications Copyright (c) 2026 VoxNexus (Apache-2.0)
// Modified in VoxNexus-sherpa-mnn for zero-copy model loading and transducer inference optimization.

#ifndef SHERPA_ONNX_CSRC_FILE_UTILS_H_
#define SHERPA_ONNX_CSRC_FILE_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

namespace sherpa_mnn {

/** Check whether a given path is a file or not
 *
 * @param filename Path to check.
 * @return Return true if the given path is a file; return false otherwise.
 */
bool FileExists(const std::string &filename);

/** Abort if the file does not exist.
 *
 * @param filename The file to check.
 */
void AssertFileExists(const std::string &filename);

std::vector<char> ReadFile(const std::string &filename);

#if __ANDROID_API__ >= 9
std::vector<char> ReadFile(AAssetManager *mgr, const std::string &filename);
#endif

#if __OHOS__
std::vector<char> ReadFile(NativeResourceManager *mgr,
                           const std::string &filename);
#endif

/** Zero-copy read-only file mapping with automatic unmap on scope exit.
 *  Falls back to a pre-sized heap read on platforms where mmap is unavailable.
 */
class MappedFile {
 public:
  explicit MappedFile(const std::string &filename);

#if __ANDROID_API__ >= 9
  MappedFile(AAssetManager *mgr, const std::string &filename);
#endif

#if __OHOS__
  MappedFile(NativeResourceManager *mgr, const std::string &filename);
#endif

  ~MappedFile();

  MappedFile(const MappedFile &) = delete;
  MappedFile &operator=(const MappedFile &) = delete;

  MappedFile(MappedFile &&other) noexcept;
  MappedFile &operator=(MappedFile &&other) noexcept;

  void *Data() const { return const_cast<uint8_t *>(data_); }
  const uint8_t *Bytes() const { return data_; }
  size_t Size() const { return size_; }

 private:
  const uint8_t *data_ = nullptr;
  size_t size_ = 0;
  bool is_mmap_ = false;
#if __ANDROID_API__ >= 9
  AAsset *asset_ = nullptr;
#endif
  std::vector<char> fallback_;
};

}  // namespace sherpa_mnn

#endif  // SHERPA_ONNX_CSRC_FILE_UTILS_H_
