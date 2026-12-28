// C interface to the vendored Cloudini library for cloudini.rs, which has the same types.

#include <cstdint>
#include <cstring>
#include <exception>

#include "cloudini_lib/cloudini.hpp"

namespace {

struct Field {
  const char* name;
  size_t name_size;
  uint32_t offset;
  uint8_t type;
  float resolution;  // 0 for none
};

struct Info {
  const Field* fields;
  size_t field_count;
  uint32_t width;
  uint32_t height;
  uint32_t point_step;
  uint8_t encoding;
  uint8_t compression;
  uint8_t version;
};

struct ErrorText {
  char text[256];  // zero-filled by the caller

  void set(const char* message) {
    std::strncpy(text, message, sizeof(text) - 1);
  }
};

Cloudini::EncodingInfo toEncodingInfo(const Info& source) {
  Cloudini::EncodingInfo info;
  for (size_t i = 0; i < source.field_count; ++i) {
    const Field& field = source.fields[i];
    Cloudini::PointField& added = info.fields.emplace_back();
    added.name.assign(field.name, field.name_size);
    added.offset = field.offset;
    added.type = static_cast<Cloudini::FieldType>(field.type);
    if (field.resolution > 0) {
      added.resolution = field.resolution;
    }
  }
  info.width = source.width;
  info.height = source.height;
  info.point_step = source.point_step;
  info.encoding_opt = static_cast<Cloudini::EncodingOptions>(source.encoding);
  info.compression_opt = static_cast<Cloudini::CompressionOption>(source.compression);
  info.version = source.version;
  info.use_threads = false;
  return info;
}

}  // namespace

extern "C" {

Cloudini::PointcloudEncoder* pureini_encoder_new(const Info* info, ErrorText* error) {
  try {
    return new Cloudini::PointcloudEncoder(toEncodingInfo(*info));
  } catch (const std::exception& exception) {
    error->set(exception.what());
    return nullptr;
  }
}

void pureini_encoder_free(Cloudini::PointcloudEncoder* encoder) {
  delete encoder;
}

// SIZE_MAX with an error if the chunks are too large.
size_t pureini_max_payload_size(const Cloudini::PointcloudEncoder* encoder, size_t points, ErrorText* error) {
  try {
    return Cloudini::MaxCompressedSize(encoder->getEncodingInfo(), points, false);
  } catch (const std::exception& exception) {
    error->set(exception.what());
    return SIZE_MAX;
  }
}

// The size of the payload, written to `output` without a header, or SIZE_MAX with an error.
size_t pureini_encode(
    Cloudini::PointcloudEncoder* encoder, uint32_t width, uint32_t height, const uint8_t* data, size_t size,
    uint8_t* output, size_t capacity, ErrorText* error) {
  try {
    encoder->setCloudSize(width, height);
    Cloudini::BufferView view(output, capacity);
    return encoder->encode(Cloudini::ConstBufferView(data, size), view, false);
  } catch (const std::exception& exception) {
    error->set(exception.what());
    return SIZE_MAX;
  }
}

bool pureini_decode(
    const Info* info, const uint8_t* payload, size_t size, uint8_t* output, size_t output_size, ErrorText* error) {
  try {
    Cloudini::PointcloudDecoder().decode(
        toEncodingInfo(*info), Cloudini::ConstBufferView(payload, size), Cloudini::BufferView(output, output_size));
    return true;
  } catch (const std::exception& exception) {
    error->set(exception.what());
    return false;
  }
}

}  // extern "C"
