// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef SODAP_REUSABLE_GEMM_ABI_H
#define SODAP_REUSABLE_GEMM_ABI_H

#include <stdint.h>

// The descriptor of the GEMM engine, shared by the hardware generator and the
// operator runtime (ReusableOperatorABI.h). Fields occupy the low 32 bits of an
// eight-byte slot, independently of the transport width. v1 locations/strides
// count 32-bit words, with one FP32 per eight bytes; v2 and v3 count bytes, FP32
// rows are packed and beat aligned, and field 13 records the DMA width. The
// runtime writes v3 only. No schedule choices occur in this interface.
enum {
  GEMM_MAGIC = 0x47454d4d,
  GEMM_VERSION = 1,
  GEMM_PACKED_VERSION = 2,
  GEMM_SOURCE_VERSION = 3, // Packed layout, explicit source-expression C presence.
  GEMM_SLOT_BYTES = 8,
  GEMM_WORD_STRIDE = 2,
  GEMM_FIELD_MAGIC = 0,
  GEMM_FIELD_VERSION,
  GEMM_FIELD_M,
  GEMM_FIELD_N,
  GEMM_FIELD_K,
  GEMM_FIELD_A,
  GEMM_FIELD_B,
  GEMM_FIELD_C,
  GEMM_FIELD_LDA,
  GEMM_FIELD_LDB,
  GEMM_FIELD_LDC,
  GEMM_FIELD_ALPHA,
  GEMM_FIELD_BETA,
  GEMM_FIELD_DMA_WIDTH, // v2 and v3; byte addresses/strides, packed FP32 rows.
  GEMM_FIELD_HAS_C, // v3: f32 0/1; beta==0 does not imply absent C.
  GEMM_FIELD_COUNT = 16,
  GEMM_HEADER_BYTES = GEMM_FIELD_COUNT * GEMM_SLOT_BYTES
};

#endif
