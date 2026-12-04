#include "zipvoice_rknn.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
using Json = nlohmann::json;
class Protocol {
  int fd_;
public:
  Protocol() : fd_(dup(STDOUT_FILENO)) {
    if (fd_ < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
      throw std::runtime_error("cannot redirect stdout");
  }
  ~Protocol() { if (fd_ >= 0) close(fd_); }
  void send(const Json &j) {
    const std::string s = j.dump() + "\n";
    size_t done = 0;
    while (done < s.size()) {
      auto n = write(fd_, s.data() + done, s.size() - done);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) throw std::runtime_error(std::string("protocol write: ") + std::strerror(errno));
      done += static_cast<size_t>(n);
    }
  }
};
void u16(std::ostream &o, uint16_t n) { o.put(char(n)); o.put(char(n >> 8)); }
void u32(std::ostream &o, uint32_t n) { u16(o, uint16_t(n)); u16(o, uint16_t(n >> 16)); }
class Wav {
  std::ofstream out_;
  uint64_t samples_ = 0;
  int rate_ = 0;
public:
  explicit Wav(const std::string &path) : out_(path, std::ios::binary | std::ios::trunc) {
    if (!out_) throw std::runtime_error("cannot open output WAV");
    for (int i = 0; i < 44; ++i) out_.put(0);
    if (!out_) throw std::runtime_error("cannot write WAV header");
  }
  void append(const float *pcm, size_t n, int rate) {
    if (rate != 24000 || (rate_ && rate_ != rate)) throw std::runtime_error("invalid WAV sample rate");
    if (n > (uint64_t(std::numeric_limits<uint32_t>::max()) - 36) / 2 - samples_)
      throw std::runtime_error("WAV exceeds RIFF size limit");
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(pcm[i])) throw std::runtime_error("non-finite PCM");
      float x = std::max(-1.f, std::min(1.f, pcm[i]));
      auto v = static_cast<int16_t>(std::lround(x < 0 ? x * 32768.f : x * 32767.f));
      u16(out_, static_cast<uint16_t>(v));
    }
    samples_ += n; rate_ = rate;
    if (!out_) throw std::runtime_error("WAV write failed");
  }
  void finish() {
    out_.seekp(0); out_.write("RIFF", 4); u32(out_, uint32_t(36 + 2 * samples_));
    out_.write("WAVEfmt ", 8); u32(out_, 16); u16(out_, 1); u16(out_, 1);
    u32(out_, 24000); u32(out_, 48000); u16(out_, 2); u16(out_, 16);
    out_.write("data", 4); u32(out_, uint32_t(2 * samples_));
    out_.flush();
    if (!out_) throw std::runtime_error("WAV finalization failed");
    out_.close();
    if (out_.fail()) throw std::runtime_error("WAV close failed");
  }
};
zipvoice::Reference reference(const Json &j) {
  zipvoice::Reference r;
  r.audio = j.at("audio").get<std::string>();
  if (j.contains("transcript") && !j.at("transcript").is_null())
    r.transcript = j.at("transcript").get<std::string>();
  r.start_s = j.value("start_s", 0.0);
  r.duration_s = j.value("duration_s", 0.0);
  return r;
}
// Drain oversized records without accumulating them. EOF with a final unterminated
// line is accepted as a record; each request remains bounded to one MiB.
bool read_record(std::string &line, bool &oversized) {
  constexpr size_t limit = 1024 * 1024;
  line.clear(); oversized = false;
  char c;
  while (std::cin.get(c)) {
    if (c == '\n') return true;
    if (line.size() < limit) line.push_back(c); else oversized = true;
  }
  if (std::cin.bad()) throw std::runtime_error("stdin read failed");
  return !line.empty() || oversized;
}
} // namespace
int main() {
  std::signal(SIGPIPE, SIG_IGN);
  try {
    Protocol protocol;
    std::unique_ptr<zipvoice::Engine> engine;
    std::string line; bool oversized;
    while (read_record(line, oversized)) {
      Json id = nullptr;
      try {
        if (oversized) throw std::invalid_argument("JSONL record exceeds 1 MiB");
        Json req = Json::parse(line);
        if (!req.is_object()) throw std::invalid_argument("request must be an object");
        if (req.contains("id")) id = req.at("id");
        auto op = req.at("op").get<std::string>();
        if (op == "initialize") {
          if (engine) throw std::invalid_argument("engine already initialized");
          const auto manifest = req.at("manifest").get<std::string>();
          if (req.contains("reference")) {
            if (req.contains("voice")) throw std::invalid_argument("reference and voice are mutually exclusive");
            engine = std::make_unique<zipvoice::Engine>(manifest, reference(req.at("reference")), req.value("mode", std::string("punctuation")));
          } else {
            auto next = std::make_unique<zipvoice::Engine>(manifest);
            if (req.contains("voice") || req.contains("mode")) {
              auto info = Json::parse(next->info());
              next->configure(req.value("voice", info.at("voice_id").get<std::string>()),
                              req.value("mode", info.at("mode").get<std::string>()));
            }
            engine = std::move(next);
          }
          protocol.send({{"id", id}, {"event", "initialized"}, {"info", Json::parse(engine->info())}});
        } else if (op == "shutdown") {
          engine.reset(); protocol.send({{"id", id}, {"event", "shutdown"}}); return 0;
        } else {
          if (!engine) throw std::invalid_argument("engine is not initialized");
          if (op == "configure") {
            engine->configure(req.at("voice").get<std::string>(), req.at("mode").get<std::string>());
            protocol.send({{"id", id}, {"event", "configured"}, {"info", Json::parse(engine->info())}});
          } else if (op == "configure_reference") {
            engine->configure_reference(reference(req.at("reference")), req.value("mode", std::string("punctuation")));
            protocol.send({{"id", id}, {"event", "configured"}, {"info", Json::parse(engine->info())}});
          } else if (op == "info") {
            protocol.send({{"id", id}, {"event", "info"}, {"info", Json::parse(engine->info())}});
          } else if (op == "synthesize") {
            Wav wav(req.at("out").get<std::string>());
            std::string metrics;
            try {
              metrics = engine->synthesize(req.at("text").get<std::string>(), req.value("speed", 1.f), req.value("seed", uint64_t(666)),
                [&](const float *pcm, size_t n, int rate, size_t index, const std::string &text) {
                  wav.append(pcm, n, rate);
                  protocol.send({{"id", id}, {"event", "segment"}, {"index", index}, {"text", text}, {"samples", n}, {"sample_rate", rate}});
                  return true;
                });
            } catch (...) {
              wav.finish();
              throw;
            }
            wav.finish();
            protocol.send({{"id", id}, {"event", "complete"}, {"metrics", Json::parse(metrics)}});
          } else throw std::invalid_argument("unknown operation");
        }
      } catch (const std::exception &e) {
        protocol.send({{"id", id}, {"event", "error"}, {"error", e.what()}});
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "zipvoice_agent: " << e.what() << '\n';
    return 1;
  }
}
