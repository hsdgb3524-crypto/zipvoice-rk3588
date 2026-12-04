#pragma once
#include "core.hpp"
namespace zv {
// Experimental sentence-first input planning. No 10/20-character hard split.
std::vector<Segment> plan_sentence_text(const std::string &text);
// Predicts complete frames, including prompt. Preserves every input byte.
std::vector<Segment> fit_capacity(const std::vector<Segment> &input, Mode mode,
                                  int prompt_frames, int max_bucket,
                                  const std::function<int(const std::string &)> &predict_frames,
                                  bool preserve_sentence_prosody = false);
}
