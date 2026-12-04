#include "reference_audio.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace zv {
namespace {
uint16_t u16(const unsigned char *p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t u32(const unsigned char *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
bool tag(const unsigned char *p, const char *s) { return std::memcmp(p, s, 4) == 0; }
void read_at(std::ifstream &f, uint64_t pos, unsigned char *p, size_t n) {
  f.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
  if (!f || !f.read(reinterpret_cast<char *>(p), static_cast<std::streamsize>(n)))
    throw std::runtime_error("truncated WAV");
}
uint64_t frames(double seconds) {
  // RIFF32 bounds the actual audio to less than 2^32 frames; this bound also
  // makes the conversion safe and avoids imprecise integer overflow checks.
  const double scaled = seconds * 24000.0;
  if (!std::isfinite(scaled) || scaled > double(UINT32_MAX))
    throw std::invalid_argument("reference time out of range");
  return static_cast<uint64_t>(std::floor(scaled + 0.5));
}
} // namespace
ReferenceSegment read_reference_segment(const std::string &path, double start, double duration) {
  if (!std::isfinite(start) || start < 0 || !std::isfinite(duration) || duration < 0 ||
      (duration != 0 && (duration < 2 || duration > 5)))
    throw std::invalid_argument("invalid reference segment time");
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open WAV");
  auto size = f.tellg();
  if (size < 12) throw std::runtime_error("invalid WAV header");
  const uint64_t file_size = static_cast<uint64_t>(size);
  unsigned char h[16];
  read_at(f, 0, h, 12);
  if (!tag(h, "RIFF") || !tag(h + 8, "WAVE") || uint64_t(u32(h + 4)) + 8 != file_size)
    throw std::runtime_error("invalid WAV RIFF length or header");
  bool have_fmt = false, have_data = false;
  uint16_t format = 0, channels = 0, align = 0, bits = 0;
  uint32_t sr = 0, rate = 0, data_size = 0;
  uint64_t data_offset = 0;
  size_t chunk_count=0;
  for (uint64_t p = 12; p < file_size;) {
    if (++chunk_count>4096) throw std::runtime_error("WAV metadata exceeds 4096 chunks");
    if (file_size - p < 8) throw std::runtime_error("truncated WAV chunk header");
    read_at(f, p, h, 8);
    uint32_t n = u32(h + 4);
    uint64_t body = p + 8, next = body + uint64_t(n) + (n & 1u);
    if (next > file_size) throw std::runtime_error("truncated WAV chunk");
    if (tag(h, "fmt ")) {
      if (have_fmt || n < 16) throw std::runtime_error("invalid WAV fmt");
      have_fmt = true;
      read_at(f, body, h, 16);
      format = u16(h); channels = u16(h + 2); sr = u32(h + 4);
      rate = u32(h + 8); align = u16(h + 12); bits = u16(h + 14);
    } else if (tag(h, "data")) {
      if (have_data) throw std::runtime_error("duplicate WAV data");
      have_data = true; data_offset = body; data_size = n;
    }
    p = next;
  }
  if (!have_fmt || !have_data || channels != 1 || sr != 24000 ||
      !((format == 1 && bits == 16) || (format == 3 && bits == 32)) ||
      align != bits / 8 || rate != sr * align || data_size % align)
    throw std::runtime_error("unsupported or corrupt WAV; require mono 24k PCM16/float32");
  const uint64_t total = data_size / align, begin = frames(start);
  if (begin > total) throw std::invalid_argument("reference start beyond WAV");
  const uint64_t count = duration == 0 ? total - begin : frames(duration);
  if (count < 2 * 24000 || count > 5 * 24000 || count > total - begin)
    throw std::invalid_argument("reference segment must fit WAV and be 2 to 5 seconds");
  std::vector<unsigned char> raw(static_cast<size_t>(count * align));
  read_at(f, data_offset + begin * align, raw.data(), raw.size());
  ReferenceSegment result{{}, double(total) / sr, double(begin) / sr, double(count) / sr};
  result.samples.resize(static_cast<size_t>(count));
  for (size_t i = 0; i < result.samples.size(); ++i) {
    if (format == 1) {
      uint16_t u = u16(raw.data() + i * 2);
      int32_t v = u < 32768 ? u : int32_t(u) - 65536;
      result.samples[i] = float(v) / 32768.f;
    } else {
      uint32_t u = u32(raw.data() + i * 4);
      float v; std::memcpy(&v, &u, sizeof v);
      if (!std::isfinite(v)) throw std::runtime_error("non-finite reference sample");
      result.samples[i] = v;
    }
  }
  return result;
}
} // namespace zv
