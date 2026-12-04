#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
namespace zv {
// Errors report a zero-based Unicode codepoint offset in normalized text.
std::string normalize_text(const std::string &text);
class Tokenizer {
public:
  Tokenizer(const std::string &tokens_tsv, const std::string &lexicon);
  std::vector<int64_t> tokenize(const std::string &text) const;

private:
  std::unordered_map<std::string, int64_t> ids_;
  std::unordered_map<std::string, std::vector<std::string>> lex_;
  size_t max_length_ = 1;
};
} // namespace zv
