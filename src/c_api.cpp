#include "engine.hpp"
#include "zipvoice_rknn.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

struct zv_handle {
  explicit zv_handle(const char *path) : engine(path) {}
  zv_handle(const char *path, bool init) : engine(path, init) {}
  zv::Engine engine;
  std::atomic<unsigned> active{0};
  std::mutex mutex, op_mutex;
  std::string error, metrics;
};
namespace {
size_t copy_string(const std::string &s, char *out, size_t cap) noexcept {
  if (out && cap) {
    const auto n = std::min(s.size(), cap - 1);
    std::memcpy(out, s.data(), n);
    out[n] = '\0';
  }
  return s.size() + 1;
}
size_t copy_string(const char *s, char *out, size_t cap) noexcept {
  if (!s) s="unknown error";
  const auto length=std::strlen(s);
  if (out && cap) {
    const auto n=std::min(length,cap-1);
    std::memcpy(out,s,n);out[n]='\0';
  }
  return length+1;
}
zv_status classify(const char *s) noexcept {
  if (!s)
    return ZV_ERROR;
  if (std::strncmp(s, "busy:", 5) == 0)
    return ZV_BUSY;
  if (std::strncmp(s, "cancelled:", 10) == 0 || std::strncmp(s, "canceled:", 9) == 0)
    return ZV_CANCELLED;
  if (std::strncmp(s, "invalid:", 8) == 0)
    return ZV_INVALID;
  if (std::strncmp(s, "io:", 3) == 0)
    return ZV_IO;
  if (std::strncmp(s, "backend:", 8) == 0)
    return ZV_BACKEND;
  return ZV_ERROR;
}
zv_status classify_exception(const std::exception &e) noexcept {
  if (dynamic_cast<const std::invalid_argument *>(&e))
    return ZV_INVALID;
  return classify(e.what());
}
void set_error(zv_handle *h, const char *s) noexcept {
  try {
    std::lock_guard<std::mutex> l(h->mutex);
    h->error = s ? s : "unknown error";
  } catch (...) {
  }
}
const char *reference_error(const char *audio, double start, double duration, const char *mode) noexcept {
  if (!audio || !*audio || !mode || !*mode)
    return "invalid: reference audio and mode are required";
  if (!std::isfinite(start) || start < 0 || !std::isfinite(duration) ||
      (duration != 0 && (duration < 2 || duration > 5)))
    return "invalid: start must be nonnegative and duration 0 or 2 to 5 seconds";
  return nullptr;
}
struct Active {
  zv_handle *h;
  explicit Active(zv_handle *p) : h(p) { ++h->active; }
  ~Active() { --h->active; }
};
} // namespace
extern "C" zv_handle *zv_create(const char *path, char *error, size_t cap) {
  try {
    if (!path || !*path) {
      copy_string("invalid: manifest is required", error, cap);
      return nullptr;
    }
    auto p = std::make_unique<zv_handle>(path);
    copy_string("", error, cap);
    return p.release();
  } catch (const std::exception &e) {
    try {
      copy_string(e.what(), error, cap);
    } catch (...) {
    }
    return nullptr;
  } catch (...) {
    try {
      copy_string("unknown error", error, cap);
    } catch (...) {
    }
    return nullptr;
  }
}
extern "C" zv_handle *zv_create_reference(const char *path, const char *audio, double start,
    double duration, const char *transcript, const char *mode, char *error, size_t cap) {
  try {
    if (!path || !*path) { copy_string("invalid: manifest is required", error, cap); return nullptr; }
    if (const char *e = reference_error(audio, start, duration, mode)) {
      copy_string(e, error, cap); return nullptr;
    }
    auto p = std::make_unique<zv_handle>(path, false);
    p->engine.configure_reference(audio, start, duration, transcript ? transcript : "", mode);
    copy_string("", error, cap); return p.release();
  } catch (const std::exception &e) { copy_string(e.what(), error, cap); return nullptr; }
    catch (...) { copy_string("unknown error", error, cap); return nullptr; }
}
extern "C" zv_status zv_configure_reference(zv_handle *h, const char *audio, double start,
    double duration, const char *transcript, const char *mode) {
  if (!h) return ZV_INVALID;
  Active active(h);
  try {
    std::unique_lock<std::mutex> operation(h->op_mutex, std::try_to_lock);
    if (!operation.owns_lock()) { set_error(h, "busy: operation active"); return ZV_BUSY; }
    if (const char *e = reference_error(audio, start, duration, mode)) {
      set_error(h, e); return ZV_INVALID;
    }
    h->engine.configure_reference(audio, start, duration, transcript ? transcript : "", mode);
    set_error(h, ""); return ZV_OK;
  } catch (const std::exception &e) { set_error(h, e.what()); return classify_exception(e); }
    catch (...) { set_error(h, "unknown error"); return ZV_ERROR; }
}
extern "C" zv_status zv_configure(zv_handle *h, const char *voice, const char *mode) {
  if (!h)
    return ZV_INVALID;
  Active active(h);
  try {
    std::unique_lock<std::mutex> operation(h->op_mutex, std::try_to_lock);
    if (!operation.owns_lock()) {
      set_error(h, "busy: operation active");
      return ZV_BUSY;
    }
    if (!voice || !mode) {
      set_error(h, "invalid: voice and mode are required");
      return ZV_INVALID;
    }
    h->engine.configure(voice, mode);
    set_error(h, "");
    return ZV_OK;
  } catch (const std::exception &e) {
    set_error(h, e.what());
    return classify_exception(e);
  } catch (...) {
    set_error(h, "unknown error");
    return ZV_ERROR;
  }
}
extern "C" zv_status zv_synthesize(zv_handle *h, const char *text, float speed, uint64_t seed,
                                   zv_audio_callback cb, void *user, char *out, size_t cap) {
  if (!h)
    return ZV_INVALID;
  Active active(h);
  try {
    std::unique_lock<std::mutex> operation(h->op_mutex, std::try_to_lock);
    if (!operation.owns_lock()) {
      set_error(h, "busy: operation active");
      return ZV_BUSY;
    }
    {
      std::lock_guard<std::mutex> l(h->mutex);
      h->metrics.clear();
      copy_string(h->metrics, out, cap);
    }
    if (!text || !cb) {
      set_error(h, "invalid: text and callback are required");
      return ZV_INVALID;
    }
    auto metrics = h->engine.synthesize(
        text, speed, seed,
        [&](size_t index, const std::string &segment, const std::vector<float> &pcm) {
          return cb(pcm.data(), pcm.size(), 24000, index, segment.c_str(), user) != 0;
        });
    auto parsed = nlohmann::json::parse(metrics);
    bool cancelled = parsed.value("cancelled", false);
    {
      std::lock_guard<std::mutex> l(h->mutex);
      h->metrics = std::move(metrics);
      copy_string(h->metrics, out, cap);
      h->error.clear();
    }
    return cancelled ? ZV_CANCELLED : ZV_OK;
  } catch (const std::exception &e) {
    set_error(h, e.what());
    return classify_exception(e);
  } catch (...) {
    set_error(h, "unknown error");
    return ZV_ERROR;
  }
}
extern "C" size_t zv_get_metrics(zv_handle *h, char *out, size_t cap) {
  if (!h)
    return 0;
  try {
    std::lock_guard<std::mutex> l(h->mutex);
    return copy_string(h->metrics, out, cap);
  } catch (...) {
    return 0;
  }
}
extern "C" size_t zv_last_error(zv_handle *h, char *out, size_t cap) {
  if (!h)
    return 0;
  try {
    std::lock_guard<std::mutex> l(h->mutex);
    return copy_string(h->error, out, cap);
  } catch (...) {
    return 0;
  }
}
extern "C" size_t zv_get_info(zv_handle *h, char *out, size_t cap) {
  if (!h)
    return 0;
  Active active(h);
  try {
    return copy_string(h->engine.info(), out, cap);
  } catch (const std::exception &e) {
    set_error(h, e.what());
    return 0;
  } catch (...) {
    set_error(h, "unknown error");
    return 0;
  }
}
extern "C" void zv_cancel(zv_handle *h) {
  if (h) {
    try {
      h->engine.cancel();
    } catch (...) {
    }
  }
}
extern "C" zv_status zv_destroy(zv_handle *h) {
  if (!h)
    return ZV_INVALID;
  if (h->active.load() != 0) {
    set_error(h, "busy: operation active");
    return ZV_BUSY;
  }
  try {
    delete h;
    return ZV_OK;
  } catch (...) {
    return ZV_ERROR;
  }
}
