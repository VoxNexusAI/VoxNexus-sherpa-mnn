// sherpa-mnn/csrc/file-utils.cc
//
// Copyright (c)  2022-2023  Xiaomi Corporation
// Modifications Copyright (c) 2026 VoxNexus (Apache-2.0)
// Modified in VoxNexus-sherpa-mnn for zero-copy model loading and transducer inference optimization.

#include "sherpa-mnn/csrc/file-utils.h"

#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "sherpa-mnn/csrc/macros.h"

namespace sherpa_mnn {

bool FileExists(const std::string &filename) {
  return std::ifstream(filename).good();
}

void AssertFileExists(const std::string &filename) {
  if (!FileExists(filename)) {
    SHERPA_ONNX_LOGE("filename '%s' does not exist", filename.c_str());
    exit(-1);
  }
}

std::vector<char> ReadFile(const std::string &filename) {
  std::ifstream input(filename, std::ios::binary | std::ios::ate);
  if (!input) {
    return {};
  }
  std::streamsize sz = input.tellg();
  if (sz <= 0) {
    return {};
  }
  input.seekg(0, std::ios::beg);
  std::vector<char> buffer(static_cast<size_t>(sz));
  if (!input.read(buffer.data(), sz)) {
    return {};
  }
  return buffer;
}

#if __ANDROID_API__ >= 9
std::vector<char> ReadFile(AAssetManager *mgr, const std::string &filename) {
  AAsset *asset = AAssetManager_open(mgr, filename.c_str(), AASSET_MODE_BUFFER);
  if (!asset) {
    __android_log_print(ANDROID_LOG_FATAL, "sherpa-mnn",
                        "Read binary file: Load %s failed", filename.c_str());
    exit(-1);
  }

  auto p = reinterpret_cast<const char *>(AAsset_getBuffer(asset));
  size_t asset_length = AAsset_getLength(asset);

  std::vector<char> buffer(p, p + asset_length);
  AAsset_close(asset);

  return buffer;
}
#endif

#if __OHOS__
std::vector<char> ReadFile(NativeResourceManager *mgr,
                           const std::string &filename) {
  std::unique_ptr<RawFile, decltype(&OH_ResourceManager_CloseRawFile)> fp(
      OH_ResourceManager_OpenRawFile(mgr, filename.c_str()),
      OH_ResourceManager_CloseRawFile);

  if (!fp) {
    std::ostringstream os;
    os << "Read file '" << filename << "' failed.";
    SHERPA_ONNX_LOGE("%s", os.str().c_str());
    return {};
  }

  auto len = static_cast<int32_t>(OH_ResourceManager_GetRawFileSize(fp.get()));

  std::vector<char> buffer(len);

  int32_t n = OH_ResourceManager_ReadRawFile(fp.get(), buffer.data(), len);

  if (n != len) {
    std::ostringstream os;
    os << "Read file '" << filename << "' failed. Number of bytes read: " << n
       << ". Expected bytes to read: " << len;
    SHERPA_ONNX_LOGE("%s", os.str().c_str());
    return {};
  }

  return buffer;
}
#endif

MappedFile::MappedFile(const std::string &filename) {
#if !defined(_WIN32)
  int fd = ::open(filename.c_str(), O_RDONLY);
  if (fd >= 0) {
    struct stat st {};
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
      size_t len = static_cast<size_t>(st.st_size);
      void *addr = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
      ::close(fd);
      if (addr != MAP_FAILED) {
#if defined(MADV_SEQUENTIAL)
        (void)::madvise(addr, len, MADV_SEQUENTIAL);
#endif
        data_ = static_cast<const uint8_t *>(addr);
        size_ = len;
        is_mmap_ = true;
        return;
      }
    } else {
      ::close(fd);
    }
  }
#endif
  fallback_ = ReadFile(filename);
  data_ = reinterpret_cast<const uint8_t *>(fallback_.data());
  size_ = fallback_.size();
}

#if __ANDROID_API__ >= 9
MappedFile::MappedFile(AAssetManager *mgr, const std::string &filename) {
  asset_ = AAssetManager_open(mgr, filename.c_str(), AASSET_MODE_BUFFER);
  if (!asset_) {
    __android_log_print(ANDROID_LOG_FATAL, "sherpa-mnn",
                        "MappedFile: Load %s failed", filename.c_str());
    exit(-1);
  }
  data_ = reinterpret_cast<const uint8_t *>(AAsset_getBuffer(asset_));
  size_ = static_cast<size_t>(AAsset_getLength(asset_));
}
#endif

#if __OHOS__
MappedFile::MappedFile(NativeResourceManager *mgr,
                       const std::string &filename) {
  fallback_ = ReadFile(mgr, filename);
  data_ = reinterpret_cast<const uint8_t *>(fallback_.data());
  size_ = fallback_.size();
}
#endif

MappedFile::~MappedFile() {
#if !defined(_WIN32)
  if (is_mmap_ && data_ != nullptr && size_ > 0) {
    ::munmap(const_cast<uint8_t *>(data_), size_);
  }
#endif
#if __ANDROID_API__ >= 9
  if (asset_ != nullptr) {
    AAsset_close(asset_);
  }
#endif
}

MappedFile::MappedFile(MappedFile &&other) noexcept { *this = std::move(other); }

MappedFile &MappedFile::operator=(MappedFile &&other) noexcept {
  if (this == &other) {
    return *this;
  }
#if !defined(_WIN32)
  if (is_mmap_ && data_ != nullptr && size_ > 0) {
    ::munmap(const_cast<uint8_t *>(data_), size_);
  }
#endif
#if __ANDROID_API__ >= 9
  if (asset_ != nullptr) {
    AAsset_close(asset_);
  }
  asset_ = other.asset_;
  other.asset_ = nullptr;
#endif
  is_mmap_ = other.is_mmap_;
  other.is_mmap_ = false;
  fallback_ = std::move(other.fallback_);
  if (!fallback_.empty()) {
    data_ = reinterpret_cast<const uint8_t *>(fallback_.data());
    size_ = fallback_.size();
  } else {
    data_ = other.data_;
    size_ = other.size_;
  }
  other.data_ = nullptr;
  other.size_ = 0;
  return *this;
}

}  // namespace sherpa_mnn
