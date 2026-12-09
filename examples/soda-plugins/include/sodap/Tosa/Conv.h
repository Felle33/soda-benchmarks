//===- Conv.h - Convolution on tosa ops -------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef SODAP_TOSA_CONV_H
#define SODAP_TOSA_CONV_H

#include "mlir/Dialect/Tosa/IR/TosaOps.h"

namespace mlir::sodap {
/// The convolution the engine runs, checked once for the host
/// (sodap-tosa-graph-host) and the hardware (sodap-tosa-outline-convolutions):
/// static positive FP32 NHWC input and output, OHWI weights, one bias per
/// output channel, and an output shape that agrees with stride, padding and
/// dilation. Emits the error.
inline LogicalResult verifyConv(tosa::Conv2DOp op) {
  auto x = dyn_cast<RankedTensorType>(op.getInput().getType());
  auto w = dyn_cast<RankedTensorType>(op.getWeight().getType());
  auto y = dyn_cast<RankedTensorType>(op.getType());
  auto bias = dyn_cast<RankedTensorType>(op.getBias().getType());
  auto dense = [](RankedTensorType t, int64_t rank) {
    return t && t.getRank() == rank && t.hasStaticShape() &&
           t.getElementType().isF32() &&
           llvm::all_of(t.getShape(), [](int64_t n) { return n > 0; });
  };
  if (!dense(x, 4) || !dense(w, 4) || !dense(y, 4) || !dense(bias, 1) ||
      bias.getDimSize(0) != w.getDimSize(0) ||
      x.getDimSize(0) != y.getDimSize(0) ||
      x.getDimSize(3) != w.getDimSize(3) || w.getDimSize(0) != y.getDimSize(3))
    return op.emitError("unsupported dense NHWC/OHWI FP32 convolution");
  auto s = op.getStride(), p = op.getPad(), d = op.getDilation();
  if (s.size() != 2 || d.size() != 2 || p.size() != 4 ||
      llvm::any_of(s, [](int64_t n) { return n <= 0; }) ||
      llvm::any_of(d, [](int64_t n) { return n <= 0; }) ||
      llvm::any_of(p, [](int64_t n) { return n < 0; }))
    return op.emitError("unsupported convolution geometry");
  for (unsigned i = 0; i < 2; ++i) {
    int64_t span = x.getDimSize(i + 1) + p[2 * i] + p[2 * i + 1] -
                   (w.getDimSize(i + 1) - 1) * d[i] - 1;
    if (span < 0 || y.getDimSize(i + 1) != span / s[i] + 1)
      return op.emitError("convolution output shape disagrees with geometry");
  }
  return success();
}
} // namespace mlir::sodap

#endif // SODAP_TOSA_CONV_H
