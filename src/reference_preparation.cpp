#include "reference_preparation.hpp"
#include "dsp.hpp"
#include "../third_party/sherpa_onnx/c-api.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utf8proc.h>

namespace zv {
namespace {

struct CloseLibrary {
  void operator()(void *handle) const { dlclose(handle); }
};

template <typename Fn> Fn symbol(void *library, const char *name) {
  auto *address = dlsym(library, name);
  if (!address)
    throw std::runtime_error(std::string("backend: missing reference preparation symbol ") + name);
  return reinterpret_cast<Fn>(address);
}

// Keep this integration optional. Preset synthesis does not load Sherpa's C API
// or instantiate either CPU model.
#define ZV_SHERPA(name) symbol<decltype(&name)>(library, #name)

std::u32string transcript_key(const std::string &text) {
  utf8proc_uint8_t *mapped = nullptr;
  const auto options = static_cast<utf8proc_option_t>(
      UTF8PROC_STABLE | UTF8PROC_COMPAT | UTF8PROC_COMPOSE | UTF8PROC_CASEFOLD);
  const auto size = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(text.data()),
                                text.size(), &mapped, options);
  std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> normalized(mapped, std::free);
  if (size < 0)
    throw std::invalid_argument("invalid: reference transcript must contain valid UTF-8");
  std::u32string key;
  for (utf8proc_ssize_t offset = 0; offset < size;) {
    utf8proc_int32_t cp;
    offset += utf8proc_iterate(mapped + offset, size - offset, &cp);
    const auto category = utf8proc_category(cp);
    if ((category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO) ||
        (category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO))
      key.push_back(static_cast<char32_t>(cp));
  }
  return key;
}

void validate_waveform(const std::vector<float> &samples, bool input) {
  if (samples.size() < 2 * kSampleRate || samples.size() > 5 * kSampleRate)
    throw std::invalid_argument("invalid: reference segment must be 2 to 5 seconds");
  double energy = 0;
  size_t clipped = 0;
  for (const float x : samples) {
    if (!std::isfinite(x))
      throw std::invalid_argument("invalid: non-finite reference samples");
    if (std::abs(x) >= 0.9999f)
      ++clipped;
    energy += static_cast<double>(x) * x;
  }
  if (input && clipped > samples.size() / 100)
    throw std::invalid_argument("invalid: reference audio is clipped");
  if (energy / samples.size() < 1e-6)
    throw std::invalid_argument("invalid: reference audio contains insufficient signal");
}

std::vector<float> extract_vocals(void *library, const std::string &model,
                                 const std::vector<float> &samples) {
  SherpaOnnxOfflineSourceSeparationConfig config{};
  config.model.uvr.model = model.c_str();
  config.model.provider = "cpu";
  config.model.num_threads = 2;
  const auto destroy = ZV_SHERPA(SherpaOnnxDestroyOfflineSourceSeparation);
  const auto destroy_result = ZV_SHERPA(SherpaOnnxDestroySourceSeparationOutput);
  std::unique_ptr<const SherpaOnnxOfflineSourceSeparation, decltype(destroy)> separator(
      ZV_SHERPA(SherpaOnnxCreateOfflineSourceSeparation)(&config), destroy);
  if (!separator)
    throw std::runtime_error("backend: could not initialize the reference separator");
  const std::array<const float *, 2> channels{samples.data(), samples.data()};
  std::unique_ptr<const SherpaOnnxSourceSeparationOutput, decltype(destroy_result)> result(
      ZV_SHERPA(SherpaOnnxOfflineSourceSeparationProcess)(
          separator.get(), channels.data(), channels.size(), samples.size(), kSampleRate),
      destroy_result);
  if (!result || !result->stems || result->num_stems != 2 || result->sample_rate != 44100)
    throw std::runtime_error("backend: invalid reference separator output");
  const auto &voice = result->stems[0];
  if (voice.n < 2 * 44100 || voice.n > 5 * 44100 + 2 || voice.num_channels != 2 ||
      !voice.samples || !voice.samples[0] || !voice.samples[1])
    throw std::runtime_error("backend: invalid reference vocal stem");
  std::vector<float> mono(voice.n);
  for (int i = 0; i < voice.n; ++i)
    mono[i] = 0.5f * (voice.samples[0][i] + voice.samples[1][i]);
  const auto free_resampler = ZV_SHERPA(SherpaOnnxDestroyLinearResampler);
  const auto free_chunk = ZV_SHERPA(SherpaOnnxLinearResamplerResampleFree);
  std::unique_ptr<const SherpaOnnxLinearResampler, decltype(free_resampler)> resampler(
      ZV_SHERPA(SherpaOnnxCreateLinearResampler)(result->sample_rate, kSampleRate, 0, 0),
      free_resampler);
  if (!resampler)
    throw std::runtime_error("backend: could not initialize reference resampler");
  std::unique_ptr<const SherpaOnnxResampleOut, decltype(free_chunk)> chunk(
      ZV_SHERPA(SherpaOnnxLinearResamplerResample)(resampler.get(), mono.data(), mono.size(), 1),
      free_chunk);
  const auto n = static_cast<int>(samples.size());
  if (!chunk || !chunk->samples || std::abs(chunk->n - n) > 2)
    throw std::runtime_error("backend: reference preparation changed the selected duration");
  std::vector<float> clean(chunk->samples, chunk->samples + chunk->n);
  clean.resize(samples.size());
  validate_waveform(clean, false);
  return clean;
}

struct Recognition {
  std::string text;
  std::string event;
};

Recognition recognize(void *library, const SherpaOnnxOfflineRecognizer *recognizer,
                      const std::vector<float> &samples) {
  const auto destroy_stream = ZV_SHERPA(SherpaOnnxDestroyOfflineStream);
  const auto destroy_result = ZV_SHERPA(SherpaOnnxDestroyOfflineRecognizerResult);
  std::unique_ptr<const SherpaOnnxOfflineStream, decltype(destroy_stream)> stream(
      ZV_SHERPA(SherpaOnnxCreateOfflineStream)(recognizer), destroy_stream);
  if (!stream)
    throw std::runtime_error("backend: could not initialize a reference ASR stream");
  ZV_SHERPA(SherpaOnnxAcceptWaveformOffline)(stream.get(), kSampleRate, samples.data(), samples.size());
  ZV_SHERPA(SherpaOnnxDecodeOfflineStream)(recognizer, stream.get());
  std::unique_ptr<const SherpaOnnxOfflineRecognizerResult, decltype(destroy_result)> result(
      ZV_SHERPA(SherpaOnnxGetOfflineStreamResult)(stream.get()), destroy_result);
  if (!result || !result->text)
    throw std::runtime_error("backend: reference ASR returned no result");
  return {result->text, result->event ? result->event : ""};
}

} // namespace

PreparedReference prepare_reference(const std::vector<float> &samples, const std::string &transcript,
                                   const ReferencePreparationModels &models) {
  validate_waveform(samples, true);
  const auto expected = transcript_key(transcript);
  if (!transcript.empty() && expected.size() < 2)
    throw std::invalid_argument("invalid: reference transcript is too short to verify");

  std::unique_ptr<void, CloseLibrary> handle(dlopen(models.library.c_str(), RTLD_NOW | RTLD_LOCAL));
  if (!handle)
    throw std::runtime_error(std::string("backend: could not load reference preparation library: ") +
                             dlerror());
  void *library = handle.get();
  if (std::string_view(ZV_SHERPA(SherpaOnnxGetVersionStr)()) != "2.0.1")
    throw std::runtime_error("backend: reference preparation requires Sherpa-ONNX 2.0.1");
  auto clean = extract_vocals(library, models.separator, samples);
  SherpaOnnxOfflineRecognizerConfig config{};
  config.feat_config.sample_rate = 16000;
  config.feat_config.feature_dim = 80;
  config.model_config.sense_voice.model = models.recognizer.c_str();
  config.model_config.sense_voice.language = "auto";
  config.model_config.tokens = models.tokens.c_str();
  config.model_config.provider = "cpu";
  config.model_config.num_threads = 2;
  config.decoding_method = "greedy_search";
  const auto destroy = ZV_SHERPA(SherpaOnnxDestroyOfflineRecognizer);
  std::unique_ptr<const SherpaOnnxOfflineRecognizer, decltype(destroy)> recognizer(
      ZV_SHERPA(SherpaOnnxCreateOfflineRecognizer)(&config), destroy);
  if (!recognizer)
    throw std::runtime_error("backend: could not initialize reference ASR");
  auto recognized = recognize(library, recognizer.get(), clean);
  const auto speech = transcript_key(recognized.text);
  if (speech.size() < 2)
    throw std::invalid_argument("invalid: no verifiable speech in reference audio");
  if (!transcript.empty() && speech != expected)
    throw std::invalid_argument("invalid: reference transcript does not match verified speech");
  if (transcript.empty() && speech != transcript_key(recognize(library, recognizer.get(), samples).text))
    throw std::invalid_argument("invalid: reference ASR disagrees before and after separation; supply the matching transcript");
  return {std::move(clean), transcript.empty() ? std::move(recognized.text) : transcript,
          std::move(recognized.event)};
}

#undef ZV_SHERPA
} // namespace zv
