#include "frontend.hpp"
#include "../third_party/utf8proc/utf8proc.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
namespace zv {
namespace {
using CP = char32_t;
std::vector<CP> decode(const std::string &s) {
  std::vector<CP> out;
  size_t i = 0;
  while (i < s.size()) {
    utf8proc_int32_t c;
    auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(s.data() + i),
                              static_cast<utf8proc_ssize_t>(s.size() - i), &c);
    if (n < 0)
      throw std::runtime_error("invalid UTF-8 at byte " + std::to_string(i));
    out.push_back(static_cast<CP>(c));
    i += static_cast<size_t>(n);
  }
  return out;
}
std::string encode(const std::vector<CP> &cs) {
  std::string s;
  for (CP c : cs) {
    utf8proc_uint8_t b[4];
    auto n = utf8proc_encode_char(static_cast<utf8proc_int32_t>(c), b);
    if (n <= 0)
      throw std::runtime_error("invalid codepoint");
    s.append(reinterpret_cast<char *>(b), static_cast<size_t>(n));
  }
  return s;
}
bool digit(CP c) {
  return c >= U'0' && c <= U'9';
}
std::u32string read_int(int n) {
  const std::u32string d = U"零一二三四五六七八九";
  if (n < 10)
    return d.substr(n, 1);
  if (n < 20)
    return U"十" + (n % 10 ? d.substr(n % 10, 1) : U"");
  if (n < 100)
    return d.substr(n / 10, 1) + U"十" + (n % 10 ? d.substr(n % 10, 1) : U"");
  int unit = n >= 1000 ? 1000 : 100;
  auto r = n % unit;
  return d.substr(n / unit, 1) + (unit == 1000 ? U"千" : U"百") +
         (r ? (r < unit / 10 ? U"零" : U"") + read_int(r) : U"");
}
bool cjk(CP c) {
  return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) ||
         (c >= 0xf900 && c <= 0xfaff);
}
bool space(CP c) {
  return utf8proc_category(static_cast<utf8proc_int32_t>(c)) == UTF8PROC_CATEGORY_ZS || c == U' ' ||
         c == U'\t' || c == U'\n' || c == U'\r';
}
} // namespace
std::string normalize_text(const std::string &text) {
  auto in = decode(text);
  std::vector<CP> out;
  const std::u32string digs = U"零一二三四五六七八九";
  for (size_t i = 0; i < in.size();) {
    if (digit(in[i])) {
      size_t b = i;
      while (i < in.size() && digit(in[i]))
        ++i;
      size_t e = i;
      bool decimal = i + 1 < in.size() && in[i] == U'.' && digit(in[i + 1]);
      size_t frac = i;
      if (decimal) {
        ++i;
        frac = i;
        while (i < in.size() && digit(in[i]))
          ++i;
      }
      std::u32string n;
      if (e - b > 4 || (!decimal && e - b == 4 && i < in.size() && in[i] == U'年')) {
        for (size_t j = b; j < e; ++j)
          n += digs[in[j] - U'0'];
      } else {
        int v = 0;
        for (size_t j = b; j < e; ++j)
          v = v * 10 + (in[j] - U'0');
        n = read_int(v);
      }
      if (decimal) {
        n += U'点';
        for (size_t j = frac; j < i; ++j)
          n += digs[in[j] - U'0'];
      }
      out.insert(out.end(), n.begin(), n.end());
      continue;
    }
    CP c = in[i++];
    switch (c) {
    case U'，':
    case U'、':
    case U'：':
    case U':':
      c = U',';
      break;
    case U'；':
      c = U';';
      break;
    case U'。':
      c = U'.';
      break;
    case U'？':
      c = U'?';
      break;
    case U'！':
      c = U'!';
      break;
    case U'…':
      out.insert(out.end(), 3, U'.');
      continue;
    default:
      break;
    }
    out.push_back(c);
  }
  auto s = encode(out);
  utf8proc_uint8_t *p = nullptr;
  auto n = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(s.data()),
                        static_cast<utf8proc_ssize_t>(s.size()), &p,
                        static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
  if (n < 0)
    throw std::runtime_error("NFC normalization failed");
  std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> holder(p, &std::free);
  return std::string(reinterpret_cast<char *>(p), static_cast<size_t>(n));
}
Tokenizer::Tokenizer(const std::string &tokens, const std::string &lexicon) {
  std::ifstream t(tokens), l(lexicon);
  if (!t || !l)
    throw std::runtime_error("cannot open token or lexicon file");
  std::string line;
  size_t line_no = 0;
  while (std::getline(t, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    auto p = line.find('\t');
    if (p == std::string::npos)
      throw std::runtime_error("invalid tokens line " + std::to_string(line_no));
    auto key = line.substr(0, p);
    decode(key);
    size_t used = 0;
    long long id;
    try {
      id = std::stoll(line.substr(p + 1), &used);
    } catch (...) {
      throw std::runtime_error("invalid token ID at line " + std::to_string(line_no));
    }
    if (used != line.size() - p - 1 || !ids_.emplace(key, id).second)
      throw std::runtime_error("invalid or duplicate token line " + std::to_string(line_no));
  }
  line_no = 0;
  while (std::getline(l, line)) {
    ++line_no;
    std::istringstream ss(line);
    std::string key, p;
    if (!(ss >> key))
      continue;
    decode(key);
    std::vector<std::string> phones;
    while (ss >> p)
      phones.push_back(p);
    if (phones.empty())
      throw std::runtime_error("empty lexicon entry at line " + std::to_string(line_no));
    max_length_ = std::max(max_length_, decode(key).size());
    lex_[key] = std::move(phones);
  }
}
std::vector<int64_t> Tokenizer::tokenize(const std::string &text) const {
  auto cs = decode(normalize_text(text));
  std::vector<int64_t> out;
  for (size_t i = 0; i < cs.size();) {
    if (space(cs[i])) {
      ++i;
      continue;
    }
    std::string one = encode({cs[i]});
    if (cs[i] == U',' || cs[i] == U'.' || cs[i] == U';' || cs[i] == U'!' || cs[i] == U'?') {
      auto it = ids_.find(one);
      if (it == ids_.end())
        throw std::runtime_error("unknown punctuation at normalized codepoint " +
                                 std::to_string(i));
      out.push_back(it->second);
      ++i;
      continue;
    }
    bool found = false;
    for (size_t len = std::min(max_length_, cs.size() - i); len > 0; --len) {
      std::vector<CP> part(cs.begin() + i, cs.begin() + i + len);
      auto it = lex_.find(encode(part));
      if (it == lex_.end())
        continue;
      for (auto &ph : it->second) {
        auto p = ids_.find(ph);
        if (p == ids_.end())
          throw std::runtime_error("unknown phoneme '" + ph + "' at normalized codepoint " +
                                   std::to_string(i));
        out.push_back(p->second);
      }
      i += len;
      found = true;
      break;
    }
    if (!found)
      throw std::runtime_error(
          std::string(cjk(cs[i]) ? "unknown character" : "unknown word or character") +
          " at normalized codepoint " + std::to_string(i) + ": " + one);
  }
  return out;
}
} // namespace zv
