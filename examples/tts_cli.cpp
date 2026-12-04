#include "zipvoice_rknn.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
void u16(std::ostream &o, uint16_t n) {
  o.put(char(n));
  o.put(char(n >> 8));
}
void u32(std::ostream &o, uint32_t n) {
  u16(o, uint16_t(n));
  u16(o, uint16_t(n >> 16));
}
class Wav {
  std::ofstream out_;
  uint64_t samples_ = 0;
  int rate_ = 0;
  bool finished_ = false;

public:
  explicit Wav(const std::string &p) : out_(p, std::ios::binary) {
    if (!out_)
      throw std::runtime_error("cannot open output WAV");
    for (int i = 0; i < 44; ++i)
      out_.put(0);
  }
  void write(const float *p, size_t n, int rate) {
    if (rate <= 0 || (rate_ && rate_ != rate))
      throw std::runtime_error("inconsistent sample rate");
    rate_ = rate;
    if (n > (uint64_t(std::numeric_limits<uint32_t>::max()) - 36) / 2 - samples_)
      throw std::runtime_error("WAV exceeds RIFF size limit");
    for (size_t i = 0; i < n; ++i) {
      float x = std::isfinite(p[i]) ? std::max(-1.f, std::min(1.f, p[i])) : 0.f;
      int16_t v = static_cast<int16_t>(std::lround(x < 0 ? x * 32768.f : x * 32767.f));
      u16(out_, static_cast<uint16_t>(v));
    }
    samples_ += n;
    if (!out_)
      throw std::runtime_error("WAV write failed");
  }
  void finish() {
    if (finished_)
      return;
    if (!rate_)
      rate_ = 24000;
    out_.seekp(0);
    out_.write("RIFF", 4);
    u32(out_, uint32_t(36 + samples_ * 2));
    out_.write("WAVEfmt ", 8);
    u32(out_, 16);
    u16(out_, 1);
    u16(out_, 1);
    u32(out_, uint32_t(rate_));
    u32(out_, uint32_t(rate_ * 2));
    u16(out_, 2);
    u16(out_, 16);
    out_.write("data", 4);
    u32(out_, uint32_t(samples_ * 2));
    out_.flush();
    if (!out_)
      throw std::runtime_error("WAV finalization failed");
    finished_ = true;
  }
  ~Wav() {
    if (!finished_) {
      try {
        finish();
      } catch (...) {
      }
    }
  }
};
std::string read_file(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot open text file: " + p);
  std::ostringstream s;
  s << f.rdbuf();
  if (f.bad())
    throw std::runtime_error("cannot read text file: " + p);
  return s.str();
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      std::cout << "Usage: zipvoice_tts --manifest PATH [--voice ID] [--mode punctuation|fixed10] "
                   "--out WAV (--text TEXT | --text-file PATH) [--metrics PATH] [--speed N] "
                   "[--seed N] [--reference-audio WAV [--reference-text TEXT | --reference-text-file PATH]] "
                   "[--reference-start S] [--reference-duration S]\n"
                   "Reference: mono 24k PCM16/float32 WAV; text must match selected segment. "
                   "Duration 0 means remainder; selected duration 2..5s.\n"
                   "       zipvoice_tts --manifest PATH --info\n";
      return 0;
    }
    bool show_info = false;
    std::map<std::string, std::string> a;
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      if (key == "--info") {
        show_info = true;
        continue;
      }
      if (key.rfind("--", 0) != 0 || i + 1 >= argc)
        throw std::runtime_error("expected --option value");
      if (!a.emplace(key, argv[++i]).second)
        throw std::runtime_error("duplicate option: " + key);
    }
    for (const auto &kv : a)
      if (kv.first != "--manifest" && kv.first != "--text" && kv.first != "--text-file" &&
          kv.first != "--out" && kv.first != "--metrics" && kv.first != "--voice" &&
          kv.first != "--mode" && kv.first != "--speed" && kv.first != "--seed" &&
          kv.first != "--reference-audio" && kv.first != "--reference-text" &&
          kv.first != "--reference-text-file" && kv.first != "--reference-start" &&
          kv.first != "--reference-duration")
        throw std::runtime_error("unknown option: " + kv.first);
    if (!a.count("--manifest"))
      throw std::runtime_error("--manifest is required");
    bool ref_options = a.count("--reference-audio") || a.count("--reference-text") ||
        a.count("--reference-text-file") || a.count("--reference-start") || a.count("--reference-duration");
    if (ref_options && (a.count("--voice") || !a.count("--reference-audio") ||
                        (a.count("--reference-text") && a.count("--reference-text-file"))))
      throw std::runtime_error("reference requires audio, accepts one transcript source and cannot combine with voice");
    std::unique_ptr<zipvoice::Engine> owned;
    if (ref_options) {
      zipvoice::Reference ref;
      ref.audio = a.at("--reference-audio");
      if (a.count("--reference-text"))
        ref.transcript = a.at("--reference-text");
      else if (a.count("--reference-text-file"))
        ref.transcript = read_file(a.at("--reference-text-file"));
      auto parse_seconds = [&](const char *key) {
        if (!a.count(key)) return 0.0;
        size_t used = 0; double v = std::stod(a.at(key), &used);
        if (used != a.at(key).size()) throw std::runtime_error(std::string("invalid number: ") + key);
        return v;
      };
      ref.start_s = parse_seconds("--reference-start");
      ref.duration_s = parse_seconds("--reference-duration");
      owned = std::make_unique<zipvoice::Engine>(a.at("--manifest"), ref,
          a.count("--mode") ? a.at("--mode") : "punctuation");
    } else owned = std::make_unique<zipvoice::Engine>(a.at("--manifest"));
    auto &engine = *owned;
    if (!ref_options && (a.count("--voice") || a.count("--mode"))) {
      auto j = nlohmann::json::parse(engine.info());
      engine.configure(a.count("--voice") ? a.at("--voice") : j.at("voice_id").get<std::string>(),
                       a.count("--mode") ? a.at("--mode") : j.at("mode").get<std::string>());
    }
    if (show_info) {
      std::cout << engine.info() << "\n";
      return 0;
    }
    if (!a.count("--out") || (a.count("--text") + a.count("--text-file") != 1))
      throw std::runtime_error(
          "required: --out WAV and exactly one of --text TEXT / --text-file PATH");
    std::string text = a.count("--text") ? a.at("--text") : read_file(a.at("--text-file"));
    float speed = a.count("--speed") ? std::stof(a.at("--speed")) : 1.f;
    uint64_t seed = a.count("--seed") ? std::stoull(a.at("--seed")) : 666;
    Wav wav(a.at("--out"));
    auto metrics = engine.synthesize(
        text, speed, seed, [&](const float *p, size_t n, int rate, size_t, const std::string &) {
          wav.write(p, n, rate);
          return true;
        });
    wav.finish();
    if (a.count("--metrics")) {
      std::ofstream f(a.at("--metrics"), std::ios::binary);
      if (!f || !(f << metrics << '\n'))
        throw std::runtime_error("cannot write metrics");
    }
    auto j = nlohmann::json::parse(metrics, nullptr, false);
    if (j.is_object()) {
      if (j.contains("ttft_ms"))
        std::cout << "TTFT: " << j["ttft_ms"] << " ms ";
      if (j.contains("rtf"))
        std::cout << "RTF: " << j["rtf"];
      std::cout << '\n';
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "zipvoice: " << e.what() << '\n';
    return 1;
  }
}
