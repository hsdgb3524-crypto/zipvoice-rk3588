#include "../src/dsp.hpp"
#include "../src/frontend.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace zv;
int main() {
  assert(normalize_text(u8"36个，2010年，12345，3.14。") ==
         u8"三十六个,二零一零年,一二三四五,三点一四.");
  assert(normalize_text("e\xCC\x81") == "\xC3\xA9");
  assert(normalize_text(u8"10 101 1001 0000年") == u8"十 一百零一 一千零一 零零零零年");
  const char *tok = "frontend_test_tokens.tmp";
  const char *lex = "frontend_test_lexicon.tmp";
  {
    std::ofstream f(tok);
    f << "a\t1\nb\t2\n,\t3\n";
  }
  {
    std::ofstream f(lex);
    f << u8"你好 a b\n你 b\n";
  }
  Tokenizer t(tok, lex);
  assert((t.tokenize(u8"你好，") == std::vector<int64_t>{1, 2, 3}));
  bool threw = false;
  try {
    t.tokenize(u8"你好坏");
  } catch (const std::runtime_error &e) {
    threw = std::string(e.what()).find("2") != std::string::npos;
  }
  assert(threw);
  threw = false;
  try {
    t.tokenize(std::string("\xff", 1));
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);
  std::remove(tok);
  std::remove(lex);
  constexpr double pi = 3.14159265358979323846;
  const size_t frames = 9, N = 1024, H = 256;
  std::vector<double> original((frames - 1) * H + N);
  for (size_t i = 0; i < original.size(); ++i)
    original[i] =
        .2 * std::sin(2 * pi * 437 * i / 24000) + .1 * std::cos(2 * pi * 1190 * i / 24000);
  std::vector<float> mag(513 * frames), co(mag.size()), si(mag.size());
  for (size_t t0 = 0; t0 < frames; ++t0)
    for (size_t k = 0; k < 513; ++k) {
      double re = 0, im = 0;
      for (size_t j = 0; j < N; ++j) {
        double z = original[t0 * H + j] * (.5 - .5 * std::cos(2 * pi * j / N));
        re += z * std::cos(2 * pi * j * k / N);
        im -= z * std::sin(2 * pi * j * k / N);
      }
      double a = std::hypot(re, im);
      size_t q = k * frames + t0;
      mag[q] = float(a);
      co[q] = a ? float(re / a) : 1;
      si[q] = a ? float(im / a) : 0;
    }
  auto y = istft(mag, co, si, frames);
  assert(y.size() == (frames - 1) * H);
  for (size_t i = 0; i < y.size(); ++i)
    assert(std::abs(y[i] - original[i + 512]) < 1e-5);
  std::vector<float> s(24000);
  for (size_t i = 0; i < s.size(); ++i)
    s[i] = float(.03 * std::sin(2 * pi * 440 * i / 24000));
  auto rms = normalize_rms(s);
  {
    std::vector<float> generated{.4f, -.2f};
    restore_reference_rms(generated, .025f);
    assert(std::abs(generated[0] - .1f) < 1e-6f);
    assert(std::abs(generated[1] + .05f) < 1e-6f);
    restore_reference_rms(generated, .18f);
    assert(std::abs(generated[0] - .1f) < 1e-6f);
  }
  assert(rms > 0 && rms < .1);
  auto mel = compute_mel(s);
  assert(mel.frames == 94 && mel.values.size() == 9400);
  for (float v : mel.values)
    assert(std::isfinite(v));
  assert(compute_mel(std::vector<float>(1024, 0.f)).frames == 5);
  auto silent_mel = compute_mel(std::vector<float>(64800, 0.f));
  assert(silent_mel.frames == 254);
  for (float v : silent_mel.values)
    assert(std::abs(v - float(.1 * std::log(1e-10))) < 1e-6f);
  std::vector<float> pause(20000, .2f);
  std::fill(pause.begin() + 4000, pause.begin() + 16000, 0);
  assert(scale_silence(pause).size() < pause.size());
  fade_edges(pause);
  assert(pause.front() == 0 && pause.back() == 0);
  std::cout << "DSP and frontend tests passed\n";
}
