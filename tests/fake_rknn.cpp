#include "../third_party/rknn/rknn_api.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
static int stage = 0, created = 0, destroyed = 0, released = 0, dups = 0;
static int frames = 4;
static float output[400];
static float captured_guidance = NAN;
extern "C" void fake_reset(int s) {
  stage = s;
  created = destroyed = released = dups = 0;
  captured_guidance = NAN;
}
extern "C" float fake_guidance() { return captured_guidance; }
extern "C" int fake_created() {
  return created;
}
extern "C" int fake_destroyed() {
  return destroyed;
}
extern "C" int fake_released() {
  return released;
}
extern "C" int rknn_init(rknn_context *c, void *, uint32_t size, uint32_t, rknn_init_extend *) {
  if (stage == 1)
    return -1;
  if (size)
    return -2;
  *c = ++created;
  return 0;
}
extern "C" int rknn_dup_context(rknn_context *, rknn_context *c) {
  if (stage == 2 && ++dups == 2)
    return -1;
  *c = ++created;
  return 0;
}
extern "C" int rknn_destroy(rknn_context) {
  ++destroyed;
  return 0;
}
extern "C" int rknn_set_core_mask(rknn_context, rknn_core_mask) {
  return stage == 3 ? -1 : 0;
}
extern "C" int rknn_query(rknn_context, rknn_query_cmd cmd, void *info, uint32_t) {
  if (stage == 4)
    return -1;
  if (cmd == RKNN_QUERY_SDK_VERSION) {
    auto *v = (rknn_sdk_version *)info;
    std::strcpy(v->api_version, "fake");
    std::strcpy(v->drv_version, "fake-driver");
    return 0;
  }
  if (cmd == RKNN_QUERY_IN_OUT_NUM) {
    auto *n = (rknn_input_output_num *)info;
    n->n_input = 6;
    n->n_output = 1;
    return 0;
  }
  auto *a = (rknn_tensor_attr *)info;
  auto i = cmd == RKNN_QUERY_OUTPUT_ATTR ? 6 : a->index;
  a->type = RKNN_TENSOR_FLOAT32;
  a->fmt = RKNN_TENSOR_NCHW;
  if (i == 0 || i == 4) {
    a->n_dims = 1;
    a->dims[0] = 1;
    a->n_elems = 1;
  } else if (i == 5) {
    a->n_dims = 2;
    a->dims[0] = 1;
    a->dims[1] = frames;
    a->n_elems = frames;
  } else {
    a->n_dims = 3;
    a->dims[0] = 1;
    a->dims[1] = frames;
    a->dims[2] = 100;
    a->n_elems = frames * 100;
  }
  if (stage == 8)
    a->fmt = RKNN_TENSOR_NHWC;
  if (stage == 11) {
    a->type = RKNN_TENSOR_FLOAT16;
    a->fmt = RKNN_TENSOR_UNDEFINED;
  }
  if (stage == 12)
    a->type = RKNN_TENSOR_INT8;
  if (stage == 13) {
    a->type = RKNN_TENSOR_FLOAT16;
    a->fmt = RKNN_TENSOR_UNDEFINED;
    a->qnt_type = RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC;
  }
  return 0;
}
extern "C" int rknn_inputs_set(rknn_context, uint32_t n, rknn_input *in) {
  if (stage == 5)
    return -1;
  if (n != 6 || in[4].type != RKNN_TENSOR_FLOAT32 || in[4].size != sizeof(float) || !in[4].buf)
    return -1;
  captured_guidance = *(const float *)in[4].buf;
  return 0;
}
extern "C" int rknn_run(rknn_context, rknn_run_extend *) {
  return stage == 6 ? -1 : 0;
}
extern "C" int rknn_outputs_get(rknn_context, uint32_t, rknn_output *o, rknn_output_extend *) {
  if (stage == 7)
    return -1;
  for (float &x : output)
    x = stage == 9 ? NAN : 0.25f;
  o->buf = output;
  o->size = sizeof(output);
  return 0;
}
extern "C" int rknn_outputs_release(rknn_context, uint32_t, rknn_output *) {
  ++released;
  return stage == 10 ? -1 : 0;
}
