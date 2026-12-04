//===- EspRuntimeMock.cpp - Mock ESP runtime for testing --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Mock implementation of the ESP accelerator runtime. Functions log their
// invocation; allocations and raw-f32 copies use real memory. Accelerator
// execution is a logging-only stub.
//
//===----------------------------------------------------------------------===//

#include "sodap/ExecutionEngine/ESPRuntime.h"

#include <cstdlib>
#include <iostream>
#include <unordered_map>

namespace {
std::unordered_map<int64_t, int64_t> allocations;

void copySharedF32(int64_t rank, void *ptr, int64_t handle, int64_t offset,
                   bool toShared, int64_t sharedStride = 1) {
  auto found = allocations.find(handle);
  if (found == allocations.end() ||
      !sodap::copyMemRefF32(rank, ptr, reinterpret_cast<void *>(handle),
                            found->second / sizeof(float), offset, toShared,
                            sharedStride))
    std::cout << "esp: invalid f32 shared-memory copy" << std::endl;
}

} // namespace

// Real, zeroed memory: the copies read and write through the handle.
extern "C" int64_t esp_alloc_shared(int64_t total_bytes) {
  std::cout << "Called: " << __func__ << std::endl;
  std::cout << "\t"
            << "total_bytes=" << total_bytes << std::endl;
  auto handle = reinterpret_cast<int64_t>(std::calloc(total_bytes, 1));
  if (handle)
    allocations[handle] = total_bytes;
  return handle;
}

extern "C" void esp_free_shared(int64_t mem_handle) {
  std::cout << "Called: " << __func__ << std::endl;
  allocations.erase(mem_handle);
  std::free(reinterpret_cast<void *>(mem_handle));
}

extern "C" void esp_copy_to_shared_f32(int64_t rank, void *ptr,
                                       int64_t handle, int64_t offset) {
  std::cout << "Called: " << __func__ << std::endl;
  copySharedF32(rank, ptr, handle, offset, true);
}

extern "C" void esp_copy_from_shared_f32(int64_t handle, int64_t offset,
                                         int64_t rank, void *ptr) {
  std::cout << "Called: " << __func__ << std::endl;
  copySharedF32(rank, ptr, handle, offset, false);
}

extern "C" void esp_copy_to_shared_f32_strided(int64_t rank, void *ptr,
                                               int64_t handle, int64_t offset,
                                               int64_t sharedStride) {
  copySharedF32(rank, ptr, handle, offset, true, sharedStride);
}

extern "C" void esp_copy_from_shared_f32_strided(int64_t handle, int64_t offset,
                                                 int64_t rank, void *ptr,
                                                 int64_t sharedStride) {
  copySharedF32(rank, ptr, handle, offset, false, sharedStride);
}

extern "C" void esp_accel_start() {
  std::cout << "Called: " << __func__ << std::endl;
}

extern "C" void esp_accel_wait() {
  std::cout << "Called: " << __func__ << std::endl;
}

namespace {
void copyPacked(int64_t rank, void *ptr, int64_t handle, int64_t offset,
                int64_t width, bool toShared) {
  auto found = allocations.find(handle);
  if (found == allocations.end() || width < 0 || width > UINT32_MAX ||
      !sodap::copyMemRefF32Packed(rank, ptr, reinterpret_cast<void *>(handle),
                                 found->second, offset, toShared, unsigned(width)))
    std::cout << "esp: invalid packed f32 shared-memory copy" << std::endl;
}
}
extern "C" void esp_copy_to_shared_f32_packed(int64_t rank, void *ptr,
    int64_t handle, int64_t offset, int64_t width) {
  copyPacked(rank, ptr, handle, offset, width, true);
}
extern "C" void esp_copy_from_shared_f32_packed(int64_t handle, int64_t offset,
    int64_t rank, void *ptr, int64_t width) {
  copyPacked(rank, ptr, handle, offset, width, false);
}
