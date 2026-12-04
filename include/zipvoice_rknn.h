#ifndef ZIPVOICE_RKNN_H
#define ZIPVOICE_RKNN_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct zv_handle zv_handle;
typedef enum zv_status {
  ZV_OK = 0,
  ZV_INVALID = 1,
  ZV_IO = 2,
  ZV_BACKEND = 3,
  ZV_BUSY = 4,
  ZV_CANCELLED = 5,
  ZV_ERROR = 6
} zv_status;
/* PCM is mono float32, valid only until callback returns. Return 0 to cancel. */
typedef int (*zv_audio_callback)(const float *pcm, size_t count, int sample_rate, size_t index,
                                 const char *text, void *user);
/* On create failure error receives a NUL-terminated diagnostic if capacity permits. */
zv_handle *zv_create(const char *manifest, char *error, size_t error_capacity);
zv_status zv_configure(zv_handle *, const char *voice_id, const char *mode);
/* Mono 24 kHz PCM16/float32 WAV. Duration 0 selects the remainder and the
 * selected segment must be 2..5 seconds. With reference_preparation enabled,
 * supplied transcripts are verified and NULL/empty selects automatic ASR.
 * Other manifests require a nonempty transcript supplied by the caller. */
zv_handle *zv_create_reference(const char *manifest, const char *audio, double start_s,
                               double duration_s, const char *transcript, const char *mode,
                               char *error, size_t error_capacity);
zv_status zv_configure_reference(zv_handle *, const char *audio, double start_s,
                                 double duration_s, const char *transcript, const char *mode);
/* Cancellation returns ZV_CANCELLED and retains complete metrics including delivered prefix.
 * A failed synthesis clears metrics; a BUSY rejection preserves the active operation. */
zv_status zv_synthesize(zv_handle *, const char *text, float speed, uint64_t seed,
                        zv_audio_callback, void *user, char *metrics, size_t metrics_capacity);
/* Getters return required bytes including NUL; a short buffer receives a truncated string. */
size_t zv_get_metrics(zv_handle *, char *buffer, size_t capacity);
size_t zv_last_error(zv_handle *, char *buffer, size_t capacity);
size_t zv_get_info(zv_handle *, char *buffer, size_t capacity);
/* cancel is thread-safe. Destroy while an operation or callback is active returns BUSY.
 * Destroy must never run concurrently with any API call; active detection is only a best-effort
 * guard. Configure, synthesize and destroy from a callback are forbidden. */
void zv_cancel(zv_handle *);
zv_status zv_destroy(zv_handle *);
#ifdef __cplusplus
}
#endif
#endif
