#include "capacity_planner.hpp"
#include <map>
#include <stdexcept>
#include <utility>

namespace zv {
namespace {
struct Rune { size_t end; unsigned cp; bool content; };
bool word(unsigned c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); }
bool space(unsigned c) {
  return c == 0x20 || (c >= 9 && c <= 13) || c == 0xa0 || c == 0x3000 ||
         (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f;
}
bool punct(unsigned c) {
  return (c >= 0x21 && c <= 0x2f) || (c >= 0x3a && c <= 0x40) || (c >= 0x5b && c <= 0x60) ||
         (c >= 0x7b && c <= 0x7e) || (c >= 0x3001 && c <= 0x303f) || (c >= 0xff01 && c <= 0xff0f) ||
         (c >= 0xff1a && c <= 0xff20) || (c >= 0xff3b && c <= 0xff40) ||
         (c >= 0xff5b && c <= 0xff65) || (c >= 0x2010 && c <= 0x2027) ||
         (c >= 0x2030 && c <= 0x205e);
}
std::vector<Rune> decode(const std::string &s) {
  std::vector<Rune> out;
  for (size_t i = 0; i < s.size();) {
    unsigned a = static_cast<unsigned char>(s[i++]), c; int n;
    if (a < 0x80) { c = a; n = 0; }
    else if (a >= 0xc2 && a <= 0xdf) { c = a & 31; n = 1; }
    else if (a >= 0xe0 && a <= 0xef) { c = a & 15; n = 2; }
    else if (a >= 0xf0 && a <= 0xf4) { c = a & 7; n = 3; }
    else throw std::invalid_argument("invalid UTF-8");
    if (i + n > s.size()) throw std::invalid_argument("truncated UTF-8");
    for (int j = 0; j < n; ++j) {
      unsigned x = static_cast<unsigned char>(s[i++]);
      if ((x & 0xc0) != 0x80) throw std::invalid_argument("invalid UTF-8 continuation");
      c = (c << 6) | (x & 63);
    }
    if ((n == 2 && c < 0x800) || (n == 3 && c < 0x10000) ||
        (c >= 0xd800 && c <= 0xdfff) || c > 0x10ffff)
      throw std::invalid_argument("invalid UTF-8 scalar");
    out.push_back({i, c, !space(c) && !punct(c)});
  }
  return out;
}
size_t count(const std::vector<Rune> &r) { size_t n = 0; for (auto x : r) n += x.content; return n; }
bool strong(unsigned c) {
  return c == '.' || c == '!' || c == '?' || c == '\n' || c == '\r' ||
         c == 0x3002 || c == 0xff01 || c == 0xff1f || c == 0x2028 || c == 0x2029;
}
bool natural_boundary(const std::vector<Rune> &r, size_t j) {
  if (!r[j + 1].content) return false;
  // Include the punctuation/space run with the preceding phrase, rather than
  // emitting a punctuation-only fragment or moving its comma to the next one.
  for (size_t k = j + 1; k && !r[k - 1].content; --k) {
    unsigned c = r[k - 1].cp;
    if (space(c) || c == ',' || c == ';' || c == ':' || c == 0x3001 ||
        c == 0xff0c || c == 0xff1b || c == 0xff1a)
      return true;
  }
  return false;
}
} // namespace
std::vector<Segment> plan_sentence_text(const std::string &text) {
  const auto r = decode(text);
  std::vector<Segment> output;
  size_t begin = 0, characters = 0;
  bool boundary = false;
  auto emit = [&](size_t end) {
    output.push_back({output.size(), text.substr(begin, end - begin), characters,
                      characters <= 10 ? 250 : 500});
    begin = end;
    characters = 0;
  };
  for (size_t i = 0; i < r.size(); ++i) {
    if (boundary && r[i].content) {
      emit(i ? r[i - 1].end : 0);
      boundary = false;
    }
    characters += r[i].content;
    if (characters && strong(r[i].cp)) boundary = true;
  }
  if (!characters) throw std::invalid_argument("text has no content");
  emit(text.size());
  return output;
}
std::vector<Segment> fit_capacity(const std::vector<Segment> &input, Mode mode, int p, int bucket,
                                  const std::function<int(const std::string &)> &predict,
                                  bool preserve_sentence_prosody) {
  if (p < 0 || bucket <= p || !predict || (mode != Mode::Fixed10 && mode != Mode::Punctuation))
    throw std::invalid_argument("invalid capacity planner configuration");
  const bool sentence_policy = preserve_sentence_prosody && mode == Mode::Punctuation;
  // Failed tokenization is cached too. Other exceptions propagate to the caller.
  std::map<std::string, std::pair<bool, int>> cache;
  size_t cache_bytes = 0;
  constexpr size_t sentence_cache_limit = 4 * 1024 * 1024;
  auto estimate = [&](const std::string &s) -> std::pair<bool, int> {
    auto it = cache.find(s); if (it != cache.end()) return it->second;
    std::pair<bool, int> result;
    try { result = {true, predict(s)}; }
    catch (const std::invalid_argument &) { result = {false, 0}; }
    if (result.first && result.second < 0) throw std::invalid_argument("negative predicted frame count");
    if (sentence_policy) {
      // A long sentence creates many distinct prefixes/suffixes. Bound retained
      // key bytes and map-node overhead instead of keeping them for the request.
      const size_t entry_bytes = s.size() + 128;
      if (entry_bytes > sentence_cache_limit) return result;
      if (cache_bytes + entry_bytes > sentence_cache_limit) {
        cache.clear();
        cache_bytes = 0;
      }
      cache_bytes += entry_bytes;
    }
    cache.emplace(s, result); return result;
  };
  const size_t limit = mode == Mode::Fixed10 ? 10 : 20;
  std::vector<Segment> output;
  auto emit = [&](const std::string &s) {
    size_t n = count(decode(s));
    if (!n) throw std::invalid_argument("segment has no content");
    output.push_back({output.size(), s, n, n <= 10 ? 250 : 500});
  };
  for (size_t i = 0; i < input.size(); ++i) {
    std::string current = input[i].text;
    if (!count(decode(current))) throw std::invalid_argument("segment has no content");
    bool tail = false;
    for (;;) {
      if (!sentence_policy && tail && i + 1 < input.size()) {
        const std::string combined = current + input[i + 1].text;
        if (count(decode(combined)) <= limit) {
          auto prediction = estimate(combined);
          if (prediction.first && prediction.second > p && prediction.second <= bucket) {
            current = combined; ++i;
          }
        }
      }
      auto value = estimate(current);
      if (!value.first && !sentence_policy) throw std::invalid_argument("segment token prediction failed");
      if (value.first && value.second <= p) throw std::invalid_argument("short text or speed yields no generated frames");
      if (value.first && value.second <= bucket) { emit(current); break; }
      auto runes = decode(current);
      size_t total = count(runes);
      auto find_prefix = [&](bool natural_only) {
        size_t prefix_content = 0, best = 0;
        for (size_t j = 0; j + 1 < runes.size(); ++j) {
          prefix_content += runes[j].content;
          if (!prefix_content || prefix_content == total || (word(runes[j].cp) && word(runes[j + 1].cp))) continue;
          if (natural_only && !natural_boundary(runes, j)) continue;
          auto prefix = current.substr(0, runes[j].end), suffix = current.substr(runes[j].end);
          auto a = estimate(prefix);
          if (!a.first || a.second <= p || a.second > bucket) continue;
          auto remaining = estimate(suffix);
          if (!remaining.first || (sentence_policy && remaining.second <= p)) continue;
          best = runes[j].end;
        }
        return best;
      };
      size_t best = sentence_policy ? find_prefix(true) : 0;
      if (!best) best = find_prefix(false);
      if (!best) throw std::invalid_argument("no legal nonempty prefix fits capacity");
      emit(current.substr(0, best));
      current.erase(0, best);
      tail = true;
    }
  }
  return output;
}
} // namespace zv
