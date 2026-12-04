#include "reference_audio.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
void put16(std::ostream &o, uint16_t v) { o.put(char(v)); o.put(char(v >> 8)); }
void put32(std::ostream &o, uint32_t v) { put16(o, uint16_t(v)); put16(o, uint16_t(v >> 16)); }
void tag(std::ostream &o, const char *s) { o.write(s, 4); }
// Sparse payload permits testing a long source without materializing it in RAM.
void wav(const fs::path &p, uint32_t seconds, bool floating = false, bool odd = false,
         bool duplicate = false, bool bad_float = false) {
  uint32_t bytes = seconds * 24000u * (floating ? 4 : 2);
  uint32_t extra = (odd ? 10 : 0) + (duplicate ? 24 : 0);
  std::ofstream o(p, std::ios::binary | std::ios::trunc);
  tag(o, "RIFF"); put32(o, 36 + extra + bytes); tag(o, "WAVE");
  if (odd) { tag(o, "JUNK"); put32(o, 1); o.put('x'); o.put('\0'); }
  auto fmt = [&] { tag(o, "fmt "); put32(o, 16); put16(o, floating ? 3 : 1); put16(o, 1);
                   put32(o, 24000); put32(o, floating ? 96000 : 48000);
                   put16(o, floating ? 4 : 2); put16(o, floating ? 32 : 16); };
  fmt(); if (duplicate) fmt();
  tag(o, "data"); put32(o, bytes);
  auto begin = o.tellp();
  if (bad_float) put32(o, 0x7f800000u);
  else if (!floating) put16(o, 0x8000);
  o.seekp(begin + std::streamoff(bytes - 1)); o.put('\0');
}
template <class F> void rejects(F f) {
  bool rejected = false; try { f(); } catch (const std::exception &) { rejected = true; }
  assert(rejected);
}
int main() {
  auto p = fs::temp_directory_path() / "zv_reference_audio_test.wav";
  wav(p, 20, false, true);
  auto a = zv::read_reference_segment(p.string(), 0, 2);
  assert(a.samples.size() == 48000 && a.samples[0] == -1.f && a.source_duration_s == 20);
  auto b = zv::read_reference_segment(p.string(), 15, 0);
  assert(b.samples.size() == 120000 && b.selected_start_s == 15 && b.selected_duration_s == 5);
  auto c = zv::read_reference_segment(p.string(), 0.5 / 24000, 2);
  assert(c.selected_start_s == 1.0 / 24000);
  rejects([&] { zv::read_reference_segment(p.string(), 0, 0); });
  rejects([&] { zv::read_reference_segment(p.string(), 19, 2); });
  rejects([&] { zv::read_reference_segment(p.string(), -1, 2); });
  rejects([&] { zv::read_reference_segment(p.string(), 0, 5.01); });
  rejects([&] { zv::read_reference_segment(p.string(), std::numeric_limits<double>::infinity(), 2); });
  wav(p, 2, true, false, false, true);
  rejects([&] { zv::read_reference_segment(p.string(), 0, 2); });
  wav(p, 2, false, false, true);
  rejects([&] { zv::read_reference_segment(p.string(), 0, 2); });
  wav(p, 2);
  fs::resize_file(p, fs::file_size(p) - 1);
  rejects([&] { zv::read_reference_segment(p.string(), 0, 2); });
  fs::remove(p);
}
