#include "zipvoice_rknn.hpp"
#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>
static int callback(const float *, size_t, int, size_t, const char *, void *p) {
  auto *h = static_cast<zv_handle *>(p);
  assert(zv_configure(h, "a", "fixed10") == ZV_BUSY);
  assert(zv_configure_reference(h, "a.wav", 0, 2, "text", "fixed10") == ZV_BUSY);
  assert(zv_destroy(h) == ZV_BUSY);
  return 0;
}
int main() {
  char error[32];
  assert(!zv_create_reference("x", nullptr, 0, 2, "text", "punctuation", error, sizeof(error)));
  assert(error[0]);
  assert(!zv_create_reference("x", "a", -1, 2, "text", "punctuation", error, sizeof(error)));
  assert(!zv_create_reference("x", "a", 0, 1, "text", "punctuation", error, sizeof(error)));
  assert(!zv_create_reference("x", "a", 0, std::numeric_limits<double>::infinity(), "text", "punctuation", error, sizeof(error)));
  assert(!zv_create_reference("x", "a", 0, 2, "", "punctuation", error, sizeof(error)));
  auto *ref = zv_create_reference("x", "a", 0, 0, "text", "punctuation", error, sizeof(error));
  assert(ref);
  assert(zv_configure_reference(ref, "a", 0, 5, "text", "fixed10") == ZV_OK);
  assert(zv_configure_reference(ref, "a", 0, std::numeric_limits<double>::quiet_NaN(), "text", "fixed10") == ZV_INVALID);
  assert(zv_configure_reference(ref, "", 0, 2, "text", "fixed10") == ZV_INVALID);
  assert(zv_destroy(ref) == ZV_OK);
  zipvoice::Reference reference{"a", "text", 0, 2};
  zipvoice::Engine ref_engine("x", reference);
  ref_engine.configure_reference(reference);
  auto *h = zv_create("x", error, sizeof(error));
  assert(h);
  assert(zv_synthesize(h, "hello", 1, 1, callback, h, nullptr, 0) == ZV_CANCELLED);
  char m[80];
  assert(zv_get_metrics(h, m, sizeof(m)) == strlen(m) + 1);
  assert(strstr(m, "true"));
  assert(zv_synthesize(h, nullptr, 1, 1, callback, h, m, sizeof(m)) == ZV_INVALID);
  assert(m[0] == '\0' && zv_get_metrics(h, m, sizeof(m)) == 1);
  assert(zv_synthesize(h, "hello", 1, 1, callback, h, m, sizeof(m)) == ZV_CANCELLED);
  assert(strstr(m, "true"));
  assert(zv_synthesize(h, "fail", 1, 1, callback, h, m, sizeof(m)) == ZV_BACKEND);
  assert(m[0] == '\0' && zv_get_metrics(h, m, sizeof(m)) == 1);
  assert(zv_destroy(h) == ZV_OK);
  zipvoice::Engine e("x");
  bool caught = false;
  try {
    e.synthesize("x", 1, 0, [](auto, auto, auto, auto, const auto &) -> bool {
      throw std::runtime_error("callback");
    });
  } catch (const std::runtime_error &x) {
    caught = std::string(x.what()) == "callback";
  }
  assert(caught);
  auto result = e.synthesize("x", 1, 0, [](auto, auto, auto, auto, const auto &) { return false; });
  assert(result.find("true") != std::string::npos);
}
