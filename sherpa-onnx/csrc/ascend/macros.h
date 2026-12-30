// sherpa-onnx/csrc/ascend/macros.h
//
// Copyright      2025  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_ASCEND_MACROS_H_
#define SHERPA_ONNX_CSRC_ASCEND_MACROS_H_

#include <stdexcept>
#include <string>

#include "sherpa-onnx/csrc/macros.h"

// 由 C API 的创建和推理入口转换为失败结果。析构路径只记录错误。

#define SHERPA_ONNX_ASCEND_CHECK(ret, msg, ...)                         \
  do {                                                                  \
    const auto acl_status = (ret);                                      \
    if (acl_status != ACL_ERROR_NONE) {                                 \
      const char *detail = aclGetRecentErrMsg();                        \
      SHERPA_ONNX_LOGE("ACL error %d: %s", acl_status,                  \
                       detail ? detail : "unknown");                    \
      SHERPA_ONNX_LOGE(msg, ##__VA_ARGS__);                             \
      throw std::runtime_error(std::string("Ascend ACL ") +              \
                               std::to_string(acl_status) + " in " +     \
                               __func__);                                \
    }                                                                   \
  } while (0)

#endif  // SHERPA_ONNX_CSRC_ASCEND_MACROS_H_
