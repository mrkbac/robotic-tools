// C interface to Cloudini for src/pureini/__init__.py, which loads this library with ctypes.

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "cloudini_lib/cloudini.hpp"

namespace {

struct Encoder {
  Cloudini::PointcloudEncoder encoder;
  std::vector<uint8_t> output;
};

// The error of the last call that failed in this thread, or the header that it read or will write.
thread_local std::string text;

template <typename Call>
bool succeeds(Call call) {
  try {
    call();
    return true;
  } catch (const std::exception& exception) {
    text = exception.what();
    return false;
  }
}

}  // namespace

extern "C" {

const char* pureini_text() {
  return text.c_str();
}

Encoder* pureini_create_encoder(const char* yaml) {
  Encoder* encoder = nullptr;
  succeeds([&] {
    Cloudini::EncodingInfo info = Cloudini::EncodingInfoFromYAML(yaml);
    info.use_threads = false;
    text = Cloudini::EncodingInfoToYAML(info);
    encoder = new Encoder{Cloudini::PointcloudEncoder(info), {}};
  });
  return encoder;
}

void pureini_free_encoder(Encoder* encoder) {
  delete encoder;
}

// The encoded cloud, valid until the next call with this encoder, or null.
const uint8_t* pureini_encode(
    Encoder* encoder, uint32_t width, uint32_t height, const uint8_t* cloud, size_t size, size_t* encoded_size) {
  const bool is_encoded = succeeds([&] {
    encoder->encoder.setCloudSize(width, height);
    *encoded_size = encoder->encoder.encode(Cloudini::ConstBufferView(cloud, size), encoder->output);
  });
  return is_encoded ? encoder->output.data() : nullptr;
}

bool pureini_read_header(const uint8_t* encoded, size_t size) {
  return succeeds([&] {
    Cloudini::ConstBufferView input(encoded, size);
    text = Cloudini::EncodingInfoToYAML(Cloudini::DecodeHeader(input));
  });
}

bool pureini_decode(const uint8_t* encoded, size_t size, uint8_t* cloud, size_t cloud_size) {
  return succeeds([&] {
    Cloudini::ConstBufferView input(encoded, size);
    const Cloudini::EncodingInfo info = Cloudini::DecodeHeader(input);
    // Cloudini accepts these fields, and then writes outside the cloud.
    for (const auto& field : info.fields) {
      if (uint64_t{field.offset} + Cloudini::SizeOf(field.type) > info.point_step) {
        throw std::runtime_error("Field '" + field.name + "' is outside the point");
      }
    }
    const auto decode = [&](size_t capacity) {
      Cloudini::PointcloudDecoder().decode(info, input, Cloudini::BufferView(cloud, capacity));
    };
    // Version 2 has no point count, and Cloudini accepts too few points. A complete cloud does not fit in less.
    if (info.version == 2 && cloud_size > 0 && succeeds([&] { decode(cloud_size - info.point_step); })) {
      throw std::runtime_error("The cloud has fewer points than its header");
    }
    decode(cloud_size);
  });
}

}  // extern "C"
