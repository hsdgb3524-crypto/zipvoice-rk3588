#include "capacity_planner.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/resource.h>
#endif
using namespace zv;
static Segment seg(std::string s) { return {0, std::move(s), 0, 0}; }
static size_t utf8_count(const std::string &s) {
  size_t n = 0; for (unsigned char c : s) if ((c & 0xc0) != 0x80) ++n; return n;
}
static std::string join(const std::vector<Segment> &s) {
  std::string out; for (size_t i = 0; i < s.size(); ++i) { assert(s[i].index == i); out += s[i].text; } return out;
}
static void same(const std::vector<Segment> &a, const std::vector<Segment> &b) {
  assert(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i)
    assert(a[i].index == b[i].index && a[i].text == b[i].text &&
           a[i].characters == b[i].characters && a[i].generation == b[i].generation);
}
template<class F> static void rejects(F f) {
  bool ok = false; try { f(); } catch (const std::invalid_argument &) { ok = true; } assert(ok);
}
int main() {
  auto predict = [](const std::string &s) { return 100 + int(utf8_count(s)) * 10; };
  auto a = fit_capacity({seg(u8"你好")}, Mode::Fixed10, 100, 150, predict);
  assert(a.size() == 1 && a[0].text == u8"你好" && a[0].generation == 250);
  auto b = fit_capacity({seg(u8"一二三四五六七"), seg(u8"八")}, Mode::Fixed10, 100, 150, predict);
  assert(b.size() == 2 && b[0].text == u8"一二三四五" && b[1].text == u8"六七八");
  auto c = fit_capacity({seg(u8"一二三四五六七"), seg(u8"八九十十一")}, Mode::Fixed10, 100, 150, predict);
  assert(c.size() == 3 && c[1].text == u8"六七" && c[2].text == u8"八九十十一");
  auto d = fit_capacity({seg(u8"一二三四五六七八九十， 十一十二")}, Mode::Punctuation, 100, 150, predict);
  assert(join(d) == u8"一二三四五六七八九十， 十一十二" && d.size() > 2);
  rejects([&] { fit_capacity({seg("abcdefgh")}, Mode::Fixed10, 100, 150, predict); });
  rejects([&] { fit_capacity({seg(u8"一")}, Mode::Fixed10, 100, 105, predict); });
  rejects([&] { fit_capacity({seg(u8"一")}, Mode::Fixed10, -1, 100, predict); });
  rejects([&] { fit_capacity({seg(u8"一")}, Mode::Fixed10, 100, 100, predict); });
  rejects([&] { fit_capacity({seg(u8"一")}, Mode::Fixed10, 100, 120, [](const std::string &) { return -1; }); });
  rejects([&] { fit_capacity({seg(u8"一")}, Mode::Fixed10, 100, 120, [](const std::string &) { return 100; }); });
  std::map<std::string, int> calls;
  auto cached = [&](const std::string &s) { ++calls[s]; return 100 + int(utf8_count(s)) * 10; };
  auto e = fit_capacity({seg(u8"一二三四五六"), seg(u8"一二三四五六")}, Mode::Fixed10, 100, 150, cached);
  assert(join(e) == u8"一二三四五六一二三四五六");
  for (const auto &item : calls) assert(item.second == 1);

  // Opt-in policy keeps complete >20-character sentences when actual frames fit.
  const std::string first = u8"我会记录三个核心处理每段语音的开始和结束时间.";
  const std::string second = u8"较长且没有自然停顿的句子也应该选择最小的可用大桶.";
  for (const auto &text : {first, second}) {
    auto raw = plan_sentence_text(text);
    auto result = fit_capacity(raw, Mode::Punctuation, 100, 1000, predict, true);
    assert(raw.size() == 1 && result.size() == 1 && result[0].text == text);
    assert(result[0].characters > 20 && result[0].generation == 500);
  }
  auto pair = fit_capacity(plan_sentence_text(first + second), Mode::Punctuation, 100, 1000, predict, true);
  assert(pair.size() == 2 && pair[0].text == first && pair[1].text == second && join(pair) == first + second);
  const std::string short_comma = u8"痞老板,先别急.";
  auto short_result = fit_capacity(plan_sentence_text(short_comma), Mode::Punctuation, 100, 250, predict, true);
  assert(short_result.size() == 1 && short_result[0].text == short_comma);
  const std::string long_word = "uninterruptedwordlongerthantwentycharacters.";
  auto word_result = fit_capacity(plan_sentence_text(long_word), Mode::Punctuation, 100, 1000, predict, true);
  assert(word_result.size() == 1 && word_result[0].text == long_word);

  // Overflow chooses the farthest usable natural boundary before hard splitting.
  const std::string comma_overflow = u8"一,二三四五,六七八九十十一十二十三十四十五.";
  auto comma_result = fit_capacity(plan_sentence_text(comma_overflow), Mode::Punctuation, 100, 190, predict, true);
  assert(comma_result.size() > 2 && comma_result[0].text == u8"一,二三四五,");
  assert(join(comma_result) == comma_overflow);
  for (const auto &s : comma_result) assert(predict(s.text) > 100 && predict(s.text) <= 190);
  const std::string english = "alpha beta gamma delta.";
  auto words = fit_capacity(plan_sentence_text(english), Mode::Punctuation, 100, 210, predict, true);
  assert(words[0].text == "alpha beta " && join(words) == english);
  for (const auto &s : words) assert(predict(s.text) > 100 && predict(s.text) <= 210);
  const std::string semicolon = u8"甲乙;丙丁戊己;庚辛壬癸子丑.";
  auto semicolon_result = fit_capacity(plan_sentence_text(semicolon), Mode::Punctuation, 100, 190, predict, true);
  assert(semicolon_result[0].text == u8"甲乙;丙丁戊己;" && join(semicolon_result) == semicolon);

  // No carry may combine a sentence tail with text after a strong stop.
  const std::string stopped = u8"一二三四五六七八九十.甲乙.";
  auto stopped_result = fit_capacity(plan_sentence_text(stopped), Mode::Punctuation, 100, 170, predict, true);
  assert(stopped_result.size() == 3 && stopped_result[1].text == u8"八九十." &&
         stopped_result[2].text == u8"甲乙." && join(stopped_result) == stopped);
  const std::string whitespace = u8" 你好?! \r\n再见。 \n";
  auto sentence_raw = plan_sentence_text(whitespace);
  assert(sentence_raw.size() == 2 && sentence_raw[0].text == u8" 你好?! \r\n" &&
         sentence_raw[1].text == u8"再见。 \n" && join(sentence_raw) == whitespace);
  rejects([&] { plan_sentence_text(u8" \r\n?!，"); });
  rejects([&] { plan_sentence_text(std::string("\xc0\x80", 2)); });

  // Predictions are not assumed to be monotonic across tokenization boundaries.
  const std::string nonmonotonic = u8"甲,乙,丙,丁.";
  auto unusual = [&](const std::string &s) {
    if (s == nonmonotonic) return 400;
    if (s == u8"甲,乙,") return 210;
    if (s == u8"甲,乙,丙,") return 190;
    return 150;
  };
  auto nonmonotonic_result = fit_capacity(plan_sentence_text(nonmonotonic), Mode::Punctuation, 100, 200, unusual, true);
  assert(nonmonotonic_result[0].text == u8"甲,乙,丙," && join(nonmonotonic_result) == nonmonotonic);
  // A whole-sentence prediction bound failure still permits legal subsegments.
  const std::string bounded = u8"一二三四五六七八九十";
  auto bounded_predict = [&](const std::string &s) {
    if (utf8_count(s) > 8) throw std::invalid_argument("prediction bound");
    return predict(s);
  };
  auto bounded_result = fit_capacity(plan_sentence_text(bounded), Mode::Punctuation, 100, 160, bounded_predict, true);
  assert(bounded_result.size() == 2 && join(bounded_result) == bounded);
  rejects([&] { fit_capacity(plan_sentence_text("abcdefgh"), Mode::Punctuation, 100, 150, predict, true); });
  rejects([&] {
    fit_capacity(plan_sentence_text(u8"甲乙丙"), Mode::Punctuation, 100, 150,
      [](const std::string &s) {
        if (s != u8"甲乙丙") throw std::invalid_argument("indivisible token");
        return 200;
      }, true);
  });
  // Flag false remains the prior policy; Fixed10 ignores the experimental flag.
  auto fixed_input = std::vector<Segment>{seg(u8"一二三四五六七"), seg(u8"八")};
  same(b, fit_capacity(fixed_input, Mode::Fixed10, 100, 150, predict, false));
  same(b, fit_capacity(fixed_input, Mode::Fixed10, 100, 150, predict, true));
  same(d, fit_capacity({seg(u8"一二三四五六七八九十， 十一十二")}, Mode::Punctuation, 100, 150, predict, false));

  // 4096 distinct CJK characters, no punctuation: complete and bounded-memory.
  std::string long_text;
  for (unsigned cp = 0x4e00; cp < 0x4e00 + 4096; ++cp) {
    long_text.push_back(char(0xe0 | (cp >> 12)));
    long_text.push_back(char(0x80 | ((cp >> 6) & 63)));
    long_text.push_back(char(0x80 | (cp & 63)));
  }
  const auto started = std::chrono::steady_clock::now();
  auto long_result = fit_capacity(plan_sentence_text(long_text), Mode::Punctuation, 100, 500,
      [](const std::string &s) { return 100 + int(s.size() / 3) * 10; }, true);
  const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  assert(join(long_result) == long_text && long_result.size() == 103);
  for (const auto &s : long_result) assert(s.characters > 0 && s.characters <= 40);
  long max_rss_kib = 0;
#if defined(__linux__)
  rusage usage{};
  assert(getrusage(RUSAGE_SELF, &usage) == 0);
  max_rss_kib = usage.ru_maxrss;
#endif
  std::cout << "prosody_4096_wall_s=" << wall_s << " max_rss_kib=" << max_rss_kib << '\n';
}
