#include "engine.hpp"
#include "core.hpp"
#include "dsp.hpp"
#include "reference_audio.hpp"
#include "reference_preparation.hpp"
#include "boundary_cleanup.hpp"
#include "capacity_planner.hpp"
#include "duration.hpp"
#include "guidance_config.hpp"
#include "frontend.hpp"
#include "pool_switch.hpp"
#include "bank_registry.hpp"
#include "rknn_backend.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <picosha2.h>
#ifdef ZV_USE_OPENSSL
#include <openssl/evp.h>
#endif
#include <random>
#include <set>
#include <stdexcept>
#include <utility>

namespace zv {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point p) {
  return std::chrono::duration<double>(Clock::now() - p).count();
}
Ort::Env checked_env() {
  const auto *base = OrtGetApiBase();
  if (!base || !base->GetApi(ORT_API_VERSION))
    throw std::runtime_error("backend: ONNX Runtime must support API 23 or newer");
  return Ort::Env(ORT_LOGGING_LEVEL_ERROR, "zipvoice-rknn");
}
struct Artifact {
  std::string path, sha;
};
void finite(const std::vector<float> &v, const char *name) {
  for (float x : v)
    if (!std::isfinite(x))
      throw std::runtime_error(std::string("backend: non-finite ") + name);
}
std::string digest(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("io: cannot read " + path);
  std::vector<unsigned char> block(1024 * 1024);
#ifdef ZV_USE_OPENSSL
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("backend: SHA256 initialization failed");
#else
  picosha2::hash256_one_by_one hash;
#endif
  while (f) {
    f.read(reinterpret_cast<char *>(block.data()), block.size());
    auto count = static_cast<size_t>(f.gcount());
#ifdef ZV_USE_OPENSSL
    if (EVP_DigestUpdate(ctx.get(), block.data(), count) != 1)
      throw std::runtime_error("backend: SHA256 update failed");
#else
    hash.process(block.begin(), block.begin() + count);
#endif
  }
  if (f.bad())
    throw std::runtime_error("io: hash read failed " + path);
  unsigned char bytes[32];
#ifdef ZV_USE_OPENSSL
  unsigned count = 0;
  if (EVP_DigestFinal_ex(ctx.get(), bytes, &count) != 1 || count != 32)
    throw std::runtime_error("backend: SHA256 finalization failed");
#else
  hash.finish();
  hash.get_hash_bytes(bytes, bytes + 32);
#endif
  const char *digits = "0123456789abcdef";
  std::string result;
  for (auto b : bytes) {
    result.push_back(digits[b >> 4]);
    result.push_back(digits[b & 15]);
  }
  return result;
}
void verify(const Artifact &a) {
  if (digest(a.path) != a.sha)
    throw std::runtime_error("invalid: SHA256 mismatch " + a.path);
}
std::string reference_identity(const std::vector<float> &samples, const std::string &text) {
  picosha2::hash256_one_by_one h;
  const std::string version="zipvoice-reference-v1";
  h.process(version.begin(),version.end());
  auto length=[&](uint64_t n) {
    unsigned char b[8];
    for (int i=0;i<8;++i) b[i]=static_cast<unsigned char>(n>>(8*i));
    h.process(b,b+8);
  };
  length(samples.size());
  const auto *first=reinterpret_cast<const unsigned char *>(samples.data());
  h.process(first,first+samples.size()*sizeof(float));
  length(text.size());h.process(text.begin(),text.end());h.finish();
  return picosha2::get_hash_hex_string(h);
}
Mode mode_of(const std::string &s) {
  if (s == "punctuation")
    return Mode::Punctuation;
  if (s == "fixed10")
    return Mode::Fixed10;
  throw std::invalid_argument("invalid: mode must be punctuation or fixed10");
}
std::string mode_name(Mode m) {
  return m == Mode::Fixed10 ? "fixed10" : "punctuation";
}
} // namespace

class Engine::Impl {
public:
  explicit Impl(const std::string &manifest_path, bool initialize_default = true)
      : env_(checked_env()),
        mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    auto start = Clock::now();
    std::filesystem::path path = std::filesystem::absolute(manifest_path);
    base_ = path.parent_path();
    std::ifstream f(path);
    if (!f)
      throw std::runtime_error("io: cannot open manifest");
    f.seekg(0, std::ios::end);
    if (f.tellg() > 1024 * 1024)
      throw std::invalid_argument("invalid: manifest exceeds 1 MiB");
    f.seekg(0);
    config_ = Json::parse(f);
    guidance_scale_=guidance_from_config(config_);
    postprocess_profile_=config_.value("postprocess_profile",std::string("natural"));
    if (postprocess_profile_!="natural" && postprocess_profile_!="legacy")
      throw std::invalid_argument("invalid: postprocess_profile must be natural or legacy");
    prioritize_first_segment_=config_.value("prioritize_first_segment",true);
    preserve_sentence_prosody_=config_.value("preserve_sentence_prosody",false);
    if (config_.at("schema_version").get<int>() != 1)
      throw std::invalid_argument("invalid: unsupported manifest version");
    if (config_.value("steps", 4) != 4)
      throw std::invalid_argument("invalid: SDK requires four flow steps");
    workers_ = config_.value("decoder_workers", 3);
    cpu_workers_ = config_.value("cpu_workers", 2);
    cpu_threads_ = config_.value("cpu_threads", 2);
    limit_ = config_.value("max_inflight", 6);
    condition_limit_ = config_.value("max_condition_bytes", size_t(64 * 1024 * 1024));
    if (condition_limit_ < 1024 * 1024 || condition_limit_ > 256 * 1024 * 1024)
      throw std::invalid_argument("invalid: max_condition_bytes must be 1 to 256 MiB");
    if (workers_ < 1 || workers_ > 3 || cpu_workers_ < 1 || cpu_workers_ > 4 || cpu_threads_ < 1 ||
        cpu_threads_ > 4 || limit_ < 1 || limit_ > 32)
      throw std::invalid_argument("invalid: worker/thread/inflight bounds");
    library_ = config_.value("rknn_library", std::string("/usr/lib/librknnrt.so"));
    auto tokens = artifact(config_.at("tokens")), lexicon = artifact(config_.at("lexicon"));
    verify(tokens);
    verify(lexicon);
    tokenizer_ = std::make_unique<Tokenizer>(tokens.path, lexicon.path);
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(cpu_threads_);
    opts.SetInterOpNumThreads(1);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    auto encoder = artifact(config_.at("encoder")), vocoder = artifact(config_.at("vocoder"));
    exact_encoder_duration_ = has_verified_encoder_duration(encoder.sha);
    verify(encoder);
    verify(vocoder);
    encoder_ =
        std::make_unique<Ort::Session>(env_, std::filesystem::path(encoder.path).c_str(), opts);
    vocoder_ =
        std::make_unique<Ort::Session>(env_, std::filesystem::path(vocoder.path).c_str(), opts);
    signature(*encoder_, {"tokens", "prompt_tokens", "prompt_features_len", "speed"},
              {"text_condition"});
    signature(*vocoder_, {"mels"}, {"mag", "x", "y"});
    auto metadata = vocoder_->GetModelMetadata();
    Ort::AllocatorWithDefaultOptions allocator;
    for (const auto &entry :
         std::vector<std::pair<std::string, std::string>>{{"sample_rate", "24000"},
                                                          {"hop_length", "256"},
                                                          {"n_fft", "1024"},
                                                          {"win_length", "1024"},
                                                          {"model_type", "vocos"}}) {
      auto value = metadata.LookupCustomMetadataMapAllocated(entry.first.c_str(), allocator);
      if (!value || std::string(value.get()) != entry.second)
        throw std::invalid_argument("invalid: incompatible Vocos metadata " + entry.first);
    }
    for (const auto &m : config_.at("models")) {
      int b = m.at("frames").get<int>();
      if (b < 256 || b > 2048 || b % 32 || !m.at("validated").get<bool>())
        throw std::invalid_argument("invalid: invalid/unvalidated stock bucket");
      if (!stock_.emplace(b, artifact(m)).second)
        throw std::invalid_argument("invalid: duplicate bucket");
      model_config_.emplace(b, m);
    }
    if (stock_.empty())
      throw std::invalid_argument("invalid: empty model stock");
    banks_ = parse_banks(config_, model_config_);
    for (const auto &v : config_.value("voices", Json::array())) {
      auto id = v.at("id").get<std::string>();
      if (id.empty() || !voices_.emplace(id, v).second)
        throw std::invalid_argument("invalid: duplicate/empty voice id");
    }
    if (initialize_default && voices_.empty())
      throw std::invalid_argument("invalid: empty voice catalog");
    cpu_load_s_ = elapsed(start);
    deferred_init_ = !initialize_default;
    if (initialize_default)
      configure(config_.at("default_voice").get<std::string>(),
                config_.value("default_mode", std::string("punctuation")));
    load_s_ = elapsed(start);
    update_info();
  }

  void configure(const std::string &id, const std::string &mode) {
    std::unique_lock<std::mutex> guard(request_, std::try_to_lock);
    if (!guard.owns_lock())
      throw std::runtime_error("busy: another operation is active");
    Mode selected = mode_of(mode);
    auto it = voices_.find(id);
    if (it == voices_.end())
      throw std::invalid_argument("invalid: unknown voice id " + id);
    if (state_ && state_->voice == id && state_->mode == selected)
      return;
    auto begin = Clock::now();
    const auto &v = it->second;
    if (!v.value("pair_verified", false) && !config_.value("allow_unreviewed_voice", false))
      throw std::invalid_argument("invalid: voice audio/transcript pair has not been verified");
    auto audio = artifact(v.at("audio"));
    verify(audio);
    auto segment = read_reference_segment(audio.path, 0, 0);
    configure_samples(id, selected, std::move(segment.samples),
                      v.at("transcript").get<std::string>(), begin,
                      Json{{"kind","preset"},{"path",audio.path},
                           {"selected_start_s",0},{"selected_duration_s",segment.selected_duration_s},
                           {"source_duration_s",segment.source_duration_s},
                           {"pair_verified",v.value("pair_verified",false)}});
  }

  void configure_reference(const std::string &audio, double start_s, double duration_s,
                           const std::string &transcript, const std::string &mode) {
    std::unique_lock<std::mutex> guard(request_,std::try_to_lock);
    if (!guard.owns_lock()) throw std::runtime_error("busy: another operation is active");
    const auto selected=mode_of(mode);
    const bool prepare = config_.contains("reference_preparation");
    if (audio.empty() || (!prepare && transcript.empty()) || transcript.size()>65536)
      throw std::invalid_argument("invalid: reference audio and matching transcript are required");
    auto begin=Clock::now();
    const auto path=std::filesystem::absolute(audio).lexically_normal().string();
    ReferenceSegment segment;
    try { segment=read_reference_segment(path,start_s,duration_s); }
    catch (const std::invalid_argument &) { throw; }
    catch (const std::runtime_error &e) {
      if (std::string(e.what())=="cannot open WAV") throw std::runtime_error("io: cannot open reference WAV "+path);
      throw std::invalid_argument(std::string("invalid: reference WAV: ")+e.what());
    }
    const auto key=reference_identity(segment.samples,transcript);
    const std::string id="reference:"+key;
    const bool cached = state_ && state_->voice == id && state_->mode == selected;
    Json origin = cached ? state_->reference_origin :
                           Json{{"kind","caller_reference"},{"content_sha256",key},{"pair_verified",false}};
    origin.update({{"path",path},{"selected_start_s",segment.selected_start_s},
                   {"selected_duration_s",segment.selected_duration_s},
                   {"source_duration_s",segment.source_duration_s}});
    if (cached) {
      auto previous=std::move(state_->reference_origin);
      state_->reference_origin=std::move(origin);
      try { update_info(); }
      catch (...) { state_->reference_origin=std::move(previous);throw; }
      return;
    }
    std::string accepted_text = transcript;
    if (prepare) {
      const auto started = Clock::now();
      const auto &settings = config_.at("reference_preparation");
      const auto library = artifact(settings.at("library")), separator = artifact(settings.at("separator")),
                 recognizer = artifact(settings.at("recognizer")), tokens = artifact(settings.at("tokens"));
      for (const auto *asset : {&library, &separator, &recognizer, &tokens})
        verify(*asset);
      auto prepared = prepare_reference(segment.samples, transcript,
                                        {library.path, separator.path, recognizer.path, tokens.path});
      segment.samples = std::move(prepared.samples);
      accepted_text = std::move(prepared.transcript);
      origin["pair_verified"] = true;
      origin["preparation"] = {{"separator","uvr-mdx-net"},
                               {"recognizer","sensevoice"},
                               {"transcript_source",transcript.empty() ? "asr_consensus" : "caller_verified"},
                               {"transcript",accepted_text},{"asr_event",prepared.asr_event},
                               {"wall_s",elapsed(started)}};
    }
    configure_samples(id,selected,std::move(segment.samples),accepted_text,begin,std::move(origin));
    if (deferred_init_) {
      load_s_=cpu_load_s_+state_->configure_s;deferred_init_=false;update_info();
    }
  }

  void configure_samples(const std::string &id, Mode selected, std::vector<float> samples,
                         const std::string &transcript, Clock::time_point begin, Json origin) {
    auto next = std::make_unique<State>();
    next->voice = id;
    next->mode = selected;
    next->reference_origin = std::move(origin);
    if (samples.size() < 2 * kSampleRate || samples.size() > 5 * kSampleRate)
      throw std::invalid_argument("invalid: effective reference must be 2 to 5 seconds");
    next->reference_s = double(samples.size()) / kSampleRate;
    next->reference_rms = normalize_rms(samples);
    if (next->reference_rms < 1e-5f)
      throw std::invalid_argument("invalid: silent reference audio");
    next->features = compute_mel(samples);
    try { next->prompt = tokenizer_->tokenize(transcript); }
    catch (const std::runtime_error &e) {
      throw std::invalid_argument(std::string("invalid: reference transcript: ")+e.what());
    }
    if (next->prompt.empty() || next->prompt.size() > 4096)
      throw std::invalid_argument("invalid: reference transcript token count");
    next->prompt_frames = static_cast<int>(next->features.frames);
    next->reference_prep_s = elapsed(begin);
    std::vector<int> inventory;
    for (const auto &item : stock_)
      inventory.push_back(item.first);
    auto buckets = select_buckets(next->prompt_frames, inventory, selected);
    std::vector<int> previous_keys;
    if (state_)
      for (const auto &p : state_->pools)
        previous_keys.push_back(p.first);
    std::set<int> verified;
    const bool needs_shared_artifacts = std::any_of(buckets.begin(), buckets.end(), [&](int b) {
      return model_config_.at(b).value("shared_from_donor", false);
    });
    const auto bank_for = [&](const std::vector<int> &keys) {
      return select_bank(banks_, keys, config_.value("share_bucket_weights", false));
    };
    // Validate all files for the intended generation before releasing the current one.
    const Bank *chosen = bank_for(buckets);
    if (state_ && previous_keys==buckets &&
        bool(state_->weight_donor)==bool(chosen) &&
        (!chosen || state_->active_bank_id==chosen->id)) {
      // Reference features are independent of the model generation. Keep the
      // resident contexts when a new reference selects the same complete bank.
      next->active_bank_id=state_->active_bank_id;
      next->weight_layout=state_->weight_layout;
      next->generation_reused=true;
      next->configure_s=elapsed(begin);
      auto previous=std::move(state_);
      next->pools=std::move(previous->pools);
      next->weight_donor=std::move(previous->weight_donor);
      next->workspace=std::move(previous->workspace);
      state_=std::move(next);
      try { update_info(); }
      catch (...) {
        previous->workspace=std::move(state_->workspace);
        previous->pools=std::move(state_->pools);
        previous->weight_donor=std::move(state_->weight_donor);
        state_=std::move(previous);
        throw;
      }
      return;
    }
    auto check_generation = [&](const std::vector<int> &keys, const Bank *bank) {
      auto t = Clock::now();
      if (bank) verify(artifact(bank->donor));
      for (int b : keys) {
        Json model = bank ? bank->models.at(b) : model_config_.at(b);
        if (!bank && model.value("shared_from_donor", false)) model = model.at("standalone");
        verify(artifact(model));
      }
      next->model_hash_s += elapsed(t);
    };
    check_generation(buckets, chosen);
    if (config_.value("reuse_internal_workspace", false) || config_.value("share_bucket_weights", false) || needs_shared_artifacts) {
      // A generation is dismantled as a whole: the workspace borrows contexts
      // from every pool and must die before any of those contexts.
      double pool_time = 0;
      auto build_generation = [&](State &target, const std::vector<int> &keys) {
        try {
          const Bank *active = bank_for(keys);
          if (active) {
            auto bank = artifact(active->donor); verify(bank);
            target.active_bank_id = active->id;
            target.weight_layout=Json{
                {"policy",active->donor.value("sharing_policy",std::string("legacy_registered"))},
                {"logical_shared_matrix_fp16_mib",active->donor.value("logical_shared_matrix_fp16_mib",Json(nullptr))},
                {"logical_unshared_matrix_fp16_mib_per_bucket",active->donor.value("logical_unshared_matrix_fp16_mib_per_bucket",Json(nullptr))}};
            auto t = Clock::now();
            target.weight_donor = std::make_shared<RknnPool>(bank.path, 512, 1, library_, true,
                                                             std::shared_ptr<RknnPool>{}, true);
            pool_time += elapsed(t);
          }
          for (int b : keys) {
            Json model = active ? active->models.at(b) : model_config_.at(b);
            if (!active && model.value("shared_from_donor", false)) model = model.at("standalone");
            auto selected = artifact(model);
            verify(selected);
            std::shared_ptr<RknnPool> source = active ? target.weight_donor : std::shared_ptr<RknnPool>{};
            auto t = Clock::now();
            target.pools.emplace(b, std::make_shared<RknnPool>(selected.path, b, workers_, library_,
                config_.value("reuse_internal_workspace", false), source));
            pool_time += elapsed(t);
          }
          std::vector<std::shared_ptr<RknnPool>> group;
          for (const auto &p : target.pools) group.push_back(p.second);
          if (!group.empty() && config_.value("reuse_internal_workspace", false))
            target.workspace = RknnPool::bind_workspaces(group);
        } catch (...) {
          target.workspace.reset();
          target.pools.clear();
          target.weight_donor.reset();
          throw;
        }
      };
      auto previous = std::move(state_);
      if (previous) {
        previous->workspace.reset();
        previous->pools.clear();
        previous->weight_donor.reset();
      }
      try {
        build_generation(*next, buckets);
        next->pool_init_s = pool_time;
        next->configure_s = elapsed(begin);
        state_ = std::move(next);
        update_info();
      } catch (...) {
        auto original = std::current_exception();
        if (state_) {
          state_->workspace.reset();
          state_->pools.clear();
          state_->weight_donor.reset();
          state_.reset();
        }
        try {
          if (previous) build_generation(*previous, previous_keys);
          state_ = std::move(previous);
        } catch (const std::exception &e) {
          invalidate_state(e.what());
          throw PoolRollbackError(std::string("backend: configuration rollback failed: ") + e.what());
        }
        std::rethrow_exception(original);
      }
      return;
    }
    double pool_time = 0;
    auto load = [&](int b) {
      if (!verified.count(b)) {
        verify(stock_.at(b));
        verified.insert(b);
      }
      auto t = Clock::now();
      auto pool = std::make_shared<RknnPool>(stock_.at(b).path, b, workers_, library_);
      pool_time += elapsed(t);
      return pool;
    };
    std::map<int, std::shared_ptr<RknnPool>> live;
    if (state_)
      live.swap(state_->pools);
    try {
      switch_pool_set(live, buckets, load);
    } catch (const PoolRollbackError &e) {
      invalidate_state(e.what());
      throw;
    } catch (...) {
      if (state_)
        state_->pools.swap(live);
      throw;
    }
    next->pools.swap(live);
    next->pool_init_s = pool_time;
    next->configure_s = elapsed(begin);
    auto previous = std::move(state_);
    state_ = std::move(next);
    try {
      update_info();
    } catch (...) {
      auto original = std::current_exception();
      try {
        switch_pool_set(state_->pools, previous_keys, load);
        if (previous)
          previous->pools.swap(state_->pools);
        state_ = std::move(previous);
      } catch (const std::exception &e) {
        invalidate_state(e.what());
        throw PoolRollbackError(std::string("backend: configuration rollback failed: ") + e.what());
      }
      std::rethrow_exception(original);
    }
  }

  std::string synthesize(const std::string &text, float speed, uint64_t seed,
                         const std::function<bool(size_t, const std::string &,
                                                  const std::vector<float> &)> &callback) {
    auto begin = Clock::now();
    std::unique_lock<std::mutex> guard(request_, std::try_to_lock);
    if (!guard.owns_lock())
      throw std::runtime_error("busy: another operation is active");
    if (!state_)
      throw std::runtime_error("backend: no active voice configuration; call configure to recover");
    if (!callback || text.empty() || text.size() > 65536 || !std::isfinite(speed) || speed < 0.5f ||
        speed > 2.0f)
      throw std::invalid_argument("invalid: text, callback or speed (0.5 to 2.0)");
    cancelled_.store(false);
    std::string normalized;
    try {
      normalized = normalize_text(text);
    } catch (const std::runtime_error &e) {
      throw std::invalid_argument(std::string("invalid: ") + e.what());
    }
    const bool sentence_policy = preserve_sentence_prosody_ && state_->mode == Mode::Punctuation;
    auto raw = sentence_policy ? plan_sentence_text(normalized) : plan_text(normalized, state_->mode);
    size_t chars = 0;
    for (const auto &s : raw)
      chars += s.characters;
    if (chars > 4096)
      throw std::invalid_argument("invalid: text exceeds 4096 normalized content characters");
    // Validate the complete request before delivering any output.
    for (const auto &s : raw) {
      if (cancelled_.load())
        break;
      if (tokenize(s.text).empty())
        throw std::invalid_argument("invalid: segment has no tokens");
    }
    struct Encoded {
      Segment segment;
      std::vector<float> condition;
      int frames, bucket;
    };
    std::vector<Encoded> encoded;
    size_t condition_bytes = 0;
    size_t planning_encoder_probes = 0;
    const auto fitted = fit_capacity(raw,state_->mode,state_->prompt_frames,state_->pools.rbegin()->first,
        [&](const std::string &s) {
          auto ids=tokenize(s);
          if (ids.empty()) throw std::invalid_argument("invalid: segment has no tokens");
          if (exact_encoder_duration_) {
            try {
              return predict_encoder_frames(state_->prompt_frames,state_->prompt.size(),ids.size(),speed);
            } catch (const std::invalid_argument &) {
              // A complete long sentence can exceed the predictor's 100000
              // frame bound yet still have legal, capacity-fitting pieces.
              // All other duration arguments are validated before this point.
              if (sentence_policy && ids.size() <= 100000)
                return state_->pools.rbegin()->first + 1;
              throw;
            }
          }
          // Unrecognized encoder weights use the actual runtime, never an
          // assumed formula. Temporary probe output is not retained in RAM.
          if (sentence_policy && ++planning_encoder_probes > 64)
            throw std::runtime_error(
                "invalid: sentence planning exceeds 64 encoder probes; add natural sentence boundaries or disable the experimental policy");
          return static_cast<int>(encode(ids,speed).size()/kMels);
        }, sentence_policy);
    auto prepare = [&](const Segment &input) {
      if (cancelled_.load())
        return;
      if (encoded.size() >= 1024)
        throw std::invalid_argument("invalid: segment subdivision limit");
      auto ids = tokenize(input.text);
      if (ids.empty())
        throw std::invalid_argument("invalid: segment has no tokens");
      auto cond = encode(ids, speed);
      int frames = static_cast<int>(cond.size() / kMels);
      if (exact_encoder_duration_ && frames != predict_encoder_frames(state_->prompt_frames,state_->prompt.size(),ids.size(),speed))
        throw std::runtime_error("backend: encoder duration differed from verified prediction");
      if (frames <= state_->prompt_frames)
        throw std::invalid_argument(
            "invalid: encoder produced no new frames; reduce speed or change reference");
      int bucket = 0;
      for (const auto &p : state_->pools)
        if (p.first >= frames) {
          bucket = p.first;
          break;
        }
      if (!bucket) throw std::runtime_error("backend: encoded segment exceeds planned capacity");
      condition_bytes += cond.size() * sizeof(float);
      if (condition_bytes > condition_limit_)
        throw std::invalid_argument(
            "invalid: planned conditions exceed memory budget; use a smaller request");
      auto s = input;
      s.index = encoded.size();
      encoded.push_back({s, std::move(cond), frames, bucket});
    };
    for (const auto &s : fitted)
      prepare(s);
    std::string joined;
    std::vector<Segment> segments;
    for (const auto &e : encoded) {
      joined += e.segment.text;
      segments.push_back(e.segment);
    }
    if (!cancelled_.load() && joined != normalized)
      throw std::runtime_error("backend: planner lost text");
    double planning = elapsed(begin), dispatch_offset = planning, first_delivery = -1,
           last_delivery = -1;
    std::vector<std::vector<double>> steps(encoded.size());
    auto decode = [&](int core, const Segment &s, const std::atomic_bool &cancel) {
      const auto &e = encoded[s.index];
      int B = e.bucket, T = e.frames, P = state_->prompt_frames;
      std::vector<float> x(size_t(B) * kMels), tc(x.size()), sc(x.size()), mask(B);
      // Per-segment RNG: scheduling does not affect initial noise. This differs
      // from numpy's generator; a seed does not imply cross-library PCM identity.
      std::seed_seq keys{uint32_t(seed), uint32_t(seed >> 32), uint32_t(s.index)};
      std::mt19937 rng(keys);
      std::normal_distribution<float> normal;
      for (int i = 0; i < T * kMels; ++i)
        x[i] = normal(rng);
      std::copy(e.condition.begin(), e.condition.end(), tc.begin());
      std::copy(state_->features.values.begin(), state_->features.values.end(), sc.begin());
      std::fill(mask.begin(), mask.begin() + T, 1.f);
      for (int i = T; i < B; ++i)
        for (int c = 0; c < kMels; ++c) {
          x[size_t(i) * kMels + c] = x[size_t(T - 1) * kMels + c];
          tc[size_t(i) * kMels + c] = tc[size_t(T - 1) * kMels + c];
          sc[size_t(i) * kMels + c] = sc[size_t(T - 1) * kMels + c];
        }
      float times[5];
      for (int i = 0; i <= 4; ++i) {
        float t = float(i) / 4;
        times[i] = .5f * t / (1 - .5f * t);
      }
      for (int i = 0; i < 4; ++i) {
        if (cancel.load())
          return std::vector<float>{};
        auto at = Clock::now();
        auto v = state_->pools.at(B)->run(core, times[i], x, tc, sc, mask, guidance_scale_);
        steps[s.index].push_back(elapsed(at));
        float dt = times[i + 1] - times[i];
        for (int j = 0; j < T * kMels; ++j)
          x[j] += v[j] * dt;
      }
      std::vector<float> mel(x.begin() + size_t(P) * kMels, x.begin() + size_t(T) * kMels);
      finite(mel, "mel");
      return mel;
    };
    std::vector<::zipvoice::BoundaryStats> boundary_stats(encoded.size());
    std::vector<size_t> raw_samples(encoded.size()), delivered_samples(encoded.size());
    const bool natural_boundaries=postprocess_profile_=="natural";
    auto post = [&](const Segment &s, std::vector<float> mel, const std::atomic_bool &cancel) {
      if (cancel.load())
        return std::vector<float>{};
      auto pcm = vocode(mel);
      raw_samples[s.index]=pcm.size();
      if (natural_boundaries) {
        ::zipvoice::BoundaryOptions options;
        options.trim_lead=config_.value("trim_lead_transient",false);
        pcm=::zipvoice::cleanup_boundaries(pcm,options,&boundary_stats[s.index]);
      }
      if (config_.value("fade_edges", true))
        fade_edges(pcm);
      if (config_.value("compress_silence", true))
        pcm = scale_silence(pcm);
      finite(pcm, "PCM");
      float peak = 0;
      for (float f : pcm)
        peak = std::max(peak, std::abs(f));
      if (peak > .891f)
        for (auto &f : pcm)
          f *= .891f / peak;
      restore_reference_rms(pcm, state_->reference_rms);
      if (pcm.empty())
        throw std::runtime_error("backend: empty vocoder output");
      return pcm;
    };
    dispatch_offset = elapsed(begin);
    Metrics metrics;
    ::zipvoice::PcmJoiner joiner(kSampleRate);
    double join_s=0;
    const bool join_boundaries=natural_boundaries && config_.value("join_boundaries",true);
    if (!cancelled_.load())
      metrics = run_stream(
          segments, decode, post,
          [&](const Segment &s, const std::vector<float> &pcm) {
            auto join_begin=Clock::now();
            std::vector<float> joined_pcm;
            const std::vector<float> *delivery=&pcm;
            if (join_boundaries) {
              joined_pcm=joiner.push(pcm,s.index+1==encoded.size());
              delivery=&joined_pcm;
            }
            if (delivery->empty()) throw std::runtime_error("backend: empty boundary output");
            join_s+=elapsed(join_begin);
            delivered_samples[s.index]=delivery->size();
            if (first_delivery < 0)
              first_delivery = elapsed(begin);
            bool keep = callback(s.index, s.text, *delivery);
            last_delivery = elapsed(begin);
            return keep;
          },
          cancelled_, limit_, workers_, cpu_workers_,prioritize_first_segment_);
    else
      metrics.cancelled = true;
    metrics.pcm_samples=0;
    for (size_t i=0;i<metrics.segments.size();++i) {
      metrics.segments[i].pcm_samples=delivered_samples[i];
      metrics.pcm_samples+=delivered_samples[i];
    }
    double wall = elapsed(begin), audio = double(metrics.pcm_samples) / kSampleRate;
    Json result = {{"schema_version", 1},
                   {"voice_id", state_->voice},
                   {"mode", mode_name(state_->mode)},
                   {"steps", 4},
                   {"guidance_scale", guidance_scale_},
                   {"reference_feature_schema", "sherpa-onnx-v2.0.1-vocos"},
                   {"decoder_workers", workers_},
                   {"cpu_workers", cpu_workers_},
                   {"cpu_threads", cpu_threads_},
                   {"speed", speed},
                   {"seed", seed},
                   {"prompt_frames", state_->prompt_frames},
                   {"reference_s", state_->reference_s},
                   {"planning_s", planning},
                   {"planning_encoder_probes",planning_encoder_probes},
                   {"condition_bytes", condition_bytes},
                   {"postprocess_profile",postprocess_profile_},
                   {"prioritize_first_segment",prioritize_first_segment_},
                   {"preserve_sentence_prosody",preserve_sentence_prosody_},
                   {"sentence_prosody_applied",sentence_policy},
                   {"boundary_join_s",join_s},
                   {"wall_s", wall},
                   {"audio_s", audio},
                   {"samples", metrics.pcm_samples},
                   {"cancelled", metrics.cancelled},
                   {"peak_inflight", metrics.peak_inflight},
                   {"rtf", audio > 0 ? Json(wall / audio) : Json(nullptr)},
                   {"ttft_ms", first_delivery >= 0 ? Json(1000 * first_delivery) : Json(nullptr)},
                   {"last_callback_s", last_delivery >= 0 ? Json(last_delivery) : Json(nullptr)},
                   {"model_load_s", load_s_},
                   {"configure_s", state_->configure_s},
                   {"resident_buckets", Json::array()},
                   {"segments", Json::array()}};
    for (const auto &p : state_->pools)
      result["resident_buckets"].push_back(p.first);
    std::vector<double> busy(workers_, 0), effective(workers_, 0), net(workers_, 0);
    for (size_t i = 0; i < metrics.segments.size(); ++i) {
      const auto &m = metrics.segments[i];
      const auto &e = encoded[i];
      double duration = m.decode_end >= m.decode_start ? m.decode_end - m.decode_start : 0;
      if (m.core >= 0 && m.core < workers_) {
        busy[m.core] += duration;
        effective[m.core] += duration * double(e.frames - state_->prompt_frames) /
                             (e.bucket - state_->prompt_frames);
        net[m.core] += duration * double(e.frames - state_->prompt_frames) / e.bucket;
      }
      result["segments"].push_back({{"index", i},
                                    {"text", e.segment.text},
                                    {"characters", e.segment.characters},
                                    {"frames", e.frames},
                                    {"bucket", e.bucket},
                                    {"core", m.core},
                                    {"decode_start_s", dispatch_offset + m.decode_start},
                                    {"decode_end_s", dispatch_offset + m.decode_end},
                                    {"post_start_s", dispatch_offset + m.post_start},
                                    {"post_end_s", dispatch_offset + m.post_end},
                                    {"samples", m.pcm_samples},
                                    {"raw_samples",raw_samples[i]},
                                    {"leading_removed_samples",boundary_stats[i].leading_removed},
                                    {"trailing_removed_samples",boundary_stats[i].trailing_removed},
                                    {"transient_removed_samples",boundary_stats[i].transient_removed},
                                    {"step_s", steps[i]}});
    }
    result["core_decode_busy_s"] = busy;
    result["core_capacity_effective_s"] = effective;
    result["core_net_frame_effective_s"] = net;
    double sum = 0, eff = 0;
    for (double x : busy)
      sum += x;
    for (double x : effective)
      eff += x;
    result["three_core_api_busy_ratio"] = wall > 0 ? sum / (3 * wall) : 0;
    result["three_core_capacity_effective_ratio"] = wall > 0 ? eff / (3 * wall) : 0;
    result["utilization_note"] = "API decode spans and frame-capacity proxies; not measured NPU "
                                 "hardware occupancy or FLOP utilization";
    return result.dump();
  }
  void cancel() noexcept { cancelled_.store(true); }
  std::string info() const {
    std::lock_guard<std::mutex> lock(info_mutex_);
    return info_;
  }

private:
  void invalidate_state(const std::string &error) {
    state_.reset();
    auto value = Json{{"sdk_version", "0.2.0-draft"}, {"ready", false},
                      {"preserve_sentence_prosody",preserve_sentence_prosody_}, {"error", error}}.dump();
    std::lock_guard<std::mutex> guard(info_mutex_);
    info_.swap(value);
  }
  std::vector<int64_t> tokenize(const std::string &text) const {
    try {
      return tokenizer_->tokenize(text);
    } catch (const std::runtime_error &e) {
      throw std::invalid_argument(std::string("invalid: ") + e.what());
    }
  }
  struct State {
    std::string voice, active_bank_id;
    Mode mode;
    Mel features;
    Json reference_origin;
    Json weight_layout;
    bool generation_reused = false;
    std::vector<int64_t> prompt;
    int prompt_frames = 0;
    double reference_s = 0, configure_s = 0, reference_prep_s = 0, model_hash_s = 0,
           pool_init_s = 0;
    float reference_rms = 0;
    std::shared_ptr<RknnPool> weight_donor;
    std::map<int, std::shared_ptr<RknnPool>> pools;
    // Declared after pools so it is destroyed first.
    std::shared_ptr<RknnWorkspace> workspace;
  };
  Artifact artifact(const Json &j) const {
    Artifact a{j.at("path").get<std::string>(), j.at("sha256").get<std::string>()};
    if (a.sha.size() != 64 || a.sha.find_first_not_of("0123456789abcdef") != std::string::npos)
      throw std::invalid_argument("invalid: artifact requires lowercase SHA256");
    std::filesystem::path p(a.path);
    if (p.is_relative())
      p = base_ / p;
    a.path = p.lexically_normal().string();
    return a;
  }
  void signature(Ort::Session &s, const std::vector<std::string> &inputs,
                 const std::vector<std::string> &outputs) {
    if (s.GetInputCount() != inputs.size() || s.GetOutputCount() != outputs.size())
      throw std::invalid_argument("invalid: ONNX input/output count");
    Ort::AllocatorWithDefaultOptions a;
    for (size_t i = 0; i < inputs.size(); ++i)
      if (std::string(s.GetInputNameAllocated(i, a).get()) != inputs[i])
        throw std::invalid_argument("invalid: ONNX input signature");
    for (size_t i = 0; i < outputs.size(); ++i)
      if (std::string(s.GetOutputNameAllocated(i, a).get()) != outputs[i])
        throw std::invalid_argument("invalid: ONNX output signature");
  }
  std::vector<float> encode(std::vector<int64_t> &tokens, float speed) {
    int64_t shape[2] = {1, static_cast<int64_t>(tokens.size())},
            pshape[2] = {1, static_cast<int64_t>(state_->prompt.size())}, p = state_->prompt_frames;
    std::vector<Ort::Value> in;
    in.push_back(Ort::Value::CreateTensor<int64_t>(mem_, tokens.data(), tokens.size(), shape, 2));
    in.push_back(Ort::Value::CreateTensor<int64_t>(mem_, state_->prompt.data(),
                                                   state_->prompt.size(), pshape, 2));
    in.push_back(Ort::Value::CreateTensor<int64_t>(mem_, &p, 1, nullptr, 0));
    in.push_back(Ort::Value::CreateTensor<float>(mem_, &speed, 1, nullptr, 0));
    const char *names[] = {"tokens", "prompt_tokens", "prompt_features_len", "speed"};
    const char *out[] = {"text_condition"};
    auto values = encoder_->Run(Ort::RunOptions{nullptr}, names, in.data(), in.size(), out, 1);
    auto info = values[0].GetTensorTypeAndShapeInfo();
    auto dims = info.GetShape();
    if (dims.size() != 3 || dims[0] != 1 || dims[1] <= 0 || dims[1] > 100000 || dims[2] != kMels ||
        info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::runtime_error("backend: encoder output dimensions/type");
    auto data = values[0].GetTensorData<float>();
    std::vector<float> result(data, data + info.GetElementCount());
    finite(result, "text_condition");
    return result;
  }
  std::vector<float> vocode(std::vector<float> &mel) {
    if (mel.empty() || mel.size() % kMels)
      throw std::runtime_error("backend: invalid mel dimensions");
    int64_t frames = static_cast<int64_t>(mel.size() / kMels);
    std::vector<float> transposed(mel.size());
    for (int c = 0; c < kMels; ++c)
      for (int64_t t = 0; t < frames; ++t)
        transposed[size_t(c) * frames + t] = mel[size_t(t) * kMels + c] / .1f;
    int64_t shape[3] = {1, kMels, frames};
    auto input =
        Ort::Value::CreateTensor<float>(mem_, transposed.data(), transposed.size(), shape, 3);
    const char *names[] = {"mels"};
    const char *out[] = {"mag", "x", "y"};
    auto values = vocoder_->Run(Ort::RunOptions{nullptr}, names, &input, 1, out, 3);
    std::vector<std::vector<float>> arrays;
    size_t nframes = 0;
    for (auto &value : values) {
      auto info = value.GetTensorTypeAndShapeInfo();
      auto d = info.GetShape();
      if (d.size() != 3 || d[0] != 1 || d[1] != kBins || d[2] <= 0 || d[2] > 100000 ||
          info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("backend: Vocos dimensions/type");
      if (nframes && nframes != size_t(d[2]))
        throw std::runtime_error("backend: Vocos outputs disagree");
      nframes = size_t(d[2]);
      auto data = value.GetTensorData<float>();
      arrays.emplace_back(data, data + info.GetElementCount());
    }
    return istft(arrays[0], arrays[1], arrays[2], nframes);
  }
  void update_info() {
    if (!state_)
      return;
    Json j = {{"sdk_version", "0.2.0-draft"},
              {"ready", true},
              {"sample_rate", kSampleRate},
              {"ort_version", OrtGetApiBase()->GetVersionString()},
              {"ort_api", ORT_API_VERSION},
              {"cpu_load_s", cpu_load_s_},
              {"load_s", load_s_},
              {"configure_s", state_->configure_s},
              {"reference_prep_s", state_->reference_prep_s},
              {"model_hash_s", state_->model_hash_s},
              {"pool_init_s", state_->pool_init_s},
              {"voice_id", state_->voice},
              {"mode", mode_name(state_->mode)},
              {"prompt_frames", state_->prompt_frames},
              {"reference_s", state_->reference_s},
              {"reference_rms", state_->reference_rms},
              {"reference", state_->reference_origin},
              {"weight_layout", state_->weight_layout},
              {"generation_reused", state_->generation_reused},
              {"encoder_duration_verified", exact_encoder_duration_},
              {"postprocess_profile",postprocess_profile_},
              {"prioritize_first_segment",prioritize_first_segment_},
              {"preserve_sentence_prosody",preserve_sentence_prosody_},
              {"sentence_prosody_applied",preserve_sentence_prosody_ && state_->mode == Mode::Punctuation},
              {"steps", 4},
              {"guidance_scale", guidance_scale_},
                   {"reference_feature_schema", "sherpa-onnx-v2.0.1-vocos"},
              {"resident_buckets", Json::array()},
              {"stock_buckets", Json::array()},
              {"decoder_workers", workers_},
              {"cpu_workers", cpu_workers_},
              {"max_inflight", limit_}};
    j["share_bucket_weights"] = config_.value("share_bucket_weights", false);
    j["reuse_internal_workspace"] = config_.value("reuse_internal_workspace", false);
    j["weight_donor_loaded"] = bool(state_->weight_donor);
    j["active_bank_id"] = state_->weight_donor ? Json(state_->active_bank_id) : Json(nullptr);
#ifdef ZV_USE_OPENSSL
    j["sha256_backend"] = "openssl";
#else
    j["sha256_backend"] = "portable";
#endif
    for (const auto &p : state_->pools)
      j["resident_buckets"].push_back(p.first);
    for (const auto &p : stock_)
      j["stock_buckets"].push_back(p.first);
    j["rknn_version"] = state_->pools.begin()->second->version();
    std::lock_guard<std::mutex> guard(info_mutex_);
    info_ = j.dump();
  }
  Ort::Env env_;
  Ort::MemoryInfo mem_;
  std::unique_ptr<Ort::Session> encoder_, vocoder_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::filesystem::path base_;
  Json config_;
  std::map<int, Artifact> stock_;
  std::map<int, Json> model_config_;
  std::vector<Bank> banks_;
  std::map<std::string, Json> voices_;
  bool deferred_init_ = false;
  bool exact_encoder_duration_ = false;
  bool prioritize_first_segment_ = true;
  bool preserve_sentence_prosody_ = false;
  std::string postprocess_profile_ = "natural";
  float guidance_scale_ = 1.f;
  std::unique_ptr<State> state_;
  int workers_ = 3, cpu_workers_ = 2, cpu_threads_ = 2;
  size_t limit_ = 6, condition_limit_ = 64 * 1024 * 1024;
  std::string library_;
  double cpu_load_s_ = 0, load_s_ = 0;
  std::mutex request_;
  mutable std::mutex info_mutex_;
  std::string info_;
  std::atomic_bool cancelled_{false};
};
Engine::Engine(const std::string &p) : impl_(std::make_unique<Impl>(p)) {
}
Engine::Engine(const std::string &p, bool initialize_default)
    : impl_(std::make_unique<Impl>(p,initialize_default)) {
}
Engine::~Engine() = default;
void Engine::configure(const std::string &id, const std::string &mode) {
  impl_->configure(id, mode);
}
void Engine::configure_reference(const std::string &audio, double start_s, double duration_s,
                                 const std::string &transcript, const std::string &mode) {
  try { impl_->configure_reference(audio,start_s,duration_s,transcript,mode); }
  catch (const Ort::Exception &e) {
    throw std::runtime_error(std::string("backend: ONNX Runtime: ")+e.what());
  }
}
std::string Engine::synthesize(
    const std::string &t, float speed, uint64_t seed,
    const std::function<bool(size_t, const std::string &, const std::vector<float> &)> &cb) {
  try {
    return impl_->synthesize(t, speed, seed, cb);
  } catch (const Ort::Exception &e) {
    throw std::runtime_error(std::string("backend: ONNX Runtime: ") + e.what());
  }
}
void Engine::cancel() noexcept {
  impl_->cancel();
}
std::string Engine::info() const {
  return impl_->info();
}
} // namespace zv
