#include "core.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
namespace zv {
namespace {
struct Rune {
  std::size_t begin, end;
  unsigned cp;
  bool content, punct;
};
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
  for (std::size_t i = 0; i < s.size();) {
    auto b = i;
    unsigned a = (unsigned char)s[i++], c = 0;
    int n = 0;
    if (a < 0x80)
      c = a;
    else if (a >= 0xc2 && a <= 0xdf) {
      c = a & 31;
      n = 1;
    } else if (a >= 0xe0 && a <= 0xef) {
      c = a & 15;
      n = 2;
    } else if (a >= 0xf0 && a <= 0xf4) {
      c = a & 7;
      n = 3;
    } else
      throw std::invalid_argument("invalid UTF-8");
    if (i + n > s.size())
      throw std::invalid_argument("truncated UTF-8");
    for (int j = 0; j < n; ++j) {
      unsigned x = (unsigned char)s[i++];
      if ((x & 0xc0) != 0x80)
        throw std::invalid_argument("invalid UTF-8 continuation");
      c = (c << 6) | (x & 63);
    }
    if ((n == 2 && c < 0x800) || (n == 3 && c < 0x10000) || (c >= 0xd800 && c <= 0xdfff) ||
        c > 0x10ffff)
      throw std::invalid_argument("invalid UTF-8 scalar");
    bool p = punct(c);
    out.push_back({b, i, c, !p && !space(c), p});
  }
  return out;
}
} // namespace
std::vector<Segment> plan_text(const std::string &text, Mode mode) {
  auto rs = decode(text);
  std::size_t total = 0;
  for (auto r : rs)
    total += r.content;
  if (!total)
    throw std::invalid_argument("text has no content");
  using Range = std::pair<std::size_t, std::size_t>;
  std::vector<Range> clauses, ranges;
  std::size_t start = 0, count = 0;
  for (std::size_t i = 0; i < rs.size(); ++i) {
    count += rs[i].content;
    if (count && mode == Mode::Punctuation &&
        (rs[i].punct || rs[i].cp == '\n' || rs[i].cp == '\r')) {
      clauses.push_back({start, i + 1});
      start = i + 1;
      count = 0;
    }
  }
  if (count)
    clauses.push_back({start, rs.size()});
  else if (start < rs.size())
    clauses.back().second = rs.size();
  auto length = [&](Range range) {
    std::size_t n = 0;
    for (auto i = range.first; i < range.second; ++i) n += rs[i].content;
    return n;
  };
  Range carry{};
  bool have_carry = false;
  const std::size_t capacity = mode == Mode::Fixed10 ? 10 : 20;
  for (auto range : clauses) {
    std::size_t remaining = length(range);
    if (have_carry) {
      if (length(carry) + remaining <= capacity)
        range.first = carry.first;
      else
        ranges.push_back(carry);
      have_carry = false;
      remaining = length(range);
    }
    const bool overflowed = remaining > capacity;
    while (remaining > capacity) {
      std::size_t seen = 0, end = range.first;
      while (end < range.second && seen < capacity) seen += rs[end++].content;
      while (end < range.second && !rs[end].content) ++end;
      ranges.push_back({range.first, end});
      range.first = end;
      remaining -= capacity;
    }
    if (overflowed && remaining < capacity && mode == Mode::Punctuation) {
      carry = range;
      have_carry = true;
    } else {
      ranges.push_back(range);
    }
  }
  if (have_carry) ranges.push_back(carry);
  std::vector<Segment> out;
  for (auto range : ranges) {
    std::size_t n = 0;
    for (auto i = range.first; i < range.second; ++i)
      n += rs[i].content;
    auto b = rs[range.first].begin, e = rs[range.second - 1].end;
    out.push_back({out.size(), text.substr(b, e - b), n, n <= 10 ? 250 : 500});
  }
  return out;
}
std::vector<int> select_buckets(int p, const std::vector<int> &stock, Mode mode) {
  if (p < 0)
    throw std::invalid_argument("negative prompt frames");
  std::vector<int> out;
  for (int g : mode == Mode::Fixed10 ? std::vector<int>{250} : std::vector<int>{250, 500}) {
    long long need = (long long)p + g;
    int best = 0;
    for (int b : stock)
      if (b >= need && (best == 0 || b < best))
        best = b;
    if (!best)
      throw std::invalid_argument("no stock bucket fits prompt and generation");
    if (std::find(out.begin(), out.end(), best) == out.end())
      out.push_back(best);
  }
  return out;
}
Metrics run_stream(const std::vector<Segment> &segments, Decoder decoder, Post post,
                   Callback callback, std::atomic_bool &cancel, std::size_t limit,
                   int decoder_workers, int cpu_workers, bool prioritize_first_segment) {
  if (!limit || !decoder || !post || !callback || decoder_workers < 1 || decoder_workers > 3 ||
      cpu_workers < 1 || cpu_workers > 4)
    throw std::invalid_argument("invalid stream argument");
  for (std::size_t i = 0; i < segments.size(); ++i)
    if (segments[i].index != i)
      throw std::invalid_argument("segment indices must be sequential");
  using Clock = std::chrono::steady_clock;
  auto origin = Clock::now();
  auto now = [&]() { return std::chrono::duration<double>(Clock::now() - origin).count(); };
  struct Job {
    std::size_t i;
    std::vector<float> data;
  };
  std::mutex m;
  std::condition_variable cv;
  std::deque<Job> queue;
  std::map<std::size_t, std::vector<float>> ready;
  std::size_t next = 0, inflight = 0, emitted = 0;
  bool stop = false, first_decode_done = !prioritize_first_segment;
  std::exception_ptr error;
  Metrics result;
  result.segments.resize(segments.size());
  auto fail = [&](std::size_t) {
    std::lock_guard<std::mutex> l(m);
    if (!error)
      error = std::current_exception();
    stop = true;
    cancel.store(true);
    cv.notify_all();
  };
  auto dec = [&](int core) {
    for (;;) {
      std::size_t i;
      {
        std::unique_lock<std::mutex> l(m);
        cv.wait_for(l, std::chrono::milliseconds(10), [&] {
          return stop || cancel.load() || next >= segments.size() ||
                 (inflight < limit && (first_decode_done || next == 0));
        });
        if (stop || cancel.load() || next >= segments.size())
          return;
        if (inflight >= limit || (!first_decode_done && next != 0))
          continue;
        i = next++;
        ++inflight;
        result.peak_inflight = std::max(result.peak_inflight, inflight);
        result.segments[i].core = core;
        result.segments[i].decode_start = now();
      }
      try {
        auto data = decoder(core, segments[i], cancel);
        {
          std::lock_guard<std::mutex> l(m);
          result.segments[i].decode_end = now();
          if (i == 0)
            first_decode_done = true;
          if (!stop && !cancel.load())
            queue.push_back({i, std::move(data)});
          cv.notify_all();
        }
      } catch (...) {
        fail(i);
        return;
      }
    }
  };
  auto cpu = [&]() {
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> l(m);
        cv.wait_for(l, std::chrono::milliseconds(10), [&] {
          return stop || cancel.load() || !queue.empty() ||
                 (next == segments.size() && inflight == 0);
        });
        if (stop || cancel.load() || (queue.empty() && next == segments.size() && inflight == 0))
          return;
        if (queue.empty())
          continue;
        j = std::move(queue.front());
        queue.pop_front();
        result.segments[j.i].post_start = now();
      }
      try {
        auto pcm = post(segments[j.i], std::move(j.data), cancel);
        {
          std::lock_guard<std::mutex> l(m);
          result.segments[j.i].post_end = now();
          if (!stop && !cancel.load())
            ready.emplace(j.i, std::move(pcm));
          cv.notify_all();
        }
      } catch (...) {
        fail(j.i);
        return;
      }
    }
  };
  std::vector<std::thread> threads;
  try {
    for (int k = 0; k < decoder_workers; ++k)
      threads.emplace_back(dec, k);
    for (int k = 0; k < cpu_workers; ++k)
      threads.emplace_back(cpu);
    while (emitted < segments.size()) {
      std::vector<float> pcm;
      {
        std::unique_lock<std::mutex> l(m);
        cv.wait_for(l, std::chrono::milliseconds(10),
                    [&] { return stop || cancel.load() || ready.count(emitted); });
        if (cancel.load() || stop)
          break;
        auto it = ready.find(emitted);
        if (it == ready.end())
          continue;
        pcm = std::move(it->second);
        ready.erase(it);
      }
      double at = now();
      bool ok = callback(segments[emitted], pcm);
      {
        std::lock_guard<std::mutex> l(m);
        if (result.first_callback < 0)
          result.first_callback = at;
        result.final_callback = now();
        result.segments[emitted].pcm_samples = pcm.size();
        result.pcm_samples += pcm.size();
        ++emitted;
        --inflight;
        cv.notify_all();
      }
      if (!ok) {
        cancel.store(true);
        cv.notify_all();
        break;
      }
    }
  } catch (...) {
    std::lock_guard<std::mutex> l(m);
    if (!error)
      error = std::current_exception();
    stop = true;
    cancel.store(true);
    cv.notify_all();
  }
  {
    std::lock_guard<std::mutex> l(m);
    stop = true;
    cv.notify_all();
  }
  for (auto &t : threads)
    if (t.joinable())
      t.join();
  if (error)
    std::rethrow_exception(error);
  result.cancelled = cancel.load();
  return result;
}
} // namespace zv
