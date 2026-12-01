// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Tile sizes given by the user instead of selected by the compiler, in the
// notation the compiler reports its own selection in (tile_sizes.txt): one
// list per tiled operation, `[[40, 220, 30], [40, 220]]`.
#ifndef SODAP_CONVERSION_DATAFLOWTOLLVM_TILESIZES_H
#define SODAP_CONVERSION_DATAFLOWTOLLVM_TILESIZES_H
#include "mlir/IR/Builders.h"
#include "llvm/Support/JSON.h"
#include <string>
#include <vector>
namespace mlir::sodap {
/// Parses `text` into `sizes`. Returns an empty string, or what is wrong.
inline std::string parseTileSizes(llvm::StringRef text,
                                  std::vector<std::vector<int64_t>> &sizes) {
  auto json = llvm::json::parse(text);
  if (!json) {
    llvm::consumeError(json.takeError());
    return "tile sizes are not a list of lists of integers: " + text.str();
  }
  auto *lists = json->getAsArray();
  if (!lists || lists->empty())
    return "tile sizes are not a list of lists of integers: " + text.str();
  for (const llvm::json::Value &entry : *lists) {
    auto *list = entry.getAsArray();
    if (!list || list->empty())
      return "tile sizes are not a list of lists of integers: " + text.str();
    sizes.emplace_back();
    for (const llvm::json::Value &value : *list) {
      auto size = value.getAsInteger();
      if (!size || *size < 0)
        return "tile sizes must be non-negative integers: " + text.str();
      sizes.back().push_back(*size);
    }
  }
  return "";
}
inline ArrayAttr tileSizesAttr(Builder &b,
                               const std::vector<std::vector<int64_t>> &sizes) {
  SmallVector<Attribute> lists;
  for (const auto &list : sizes) {
    SmallVector<Attribute> values;
    for (int64_t size : list) values.push_back(b.getI64IntegerAttr(size));
    lists.push_back(b.getArrayAttr(values));
  }
  return b.getArrayAttr(lists);
}

// Admission of the tiles of the reusable engines. The compiler's selection and a tile given by the user go
// through the same function, so a tile the compiler selects is always one it accepts, and nothing is computed
// for a tile before it is admitted. Each returns an empty string, or what is wrong.

/// Largest tile dimension considered at all; storage is computed without overflow below it.
constexpr int64_t kMaxTileDimension = int64_t(1) << 20;

/// Local storage estimate of an MxNxK contraction tile (GEMM, convolution), in bytes: two slots of the A and B
/// tiles, five MxN arrays, FP32, plus 4096 bytes for descriptors and tails.
inline uint64_t contractionTileBytes(int64_t m, int64_t n, int64_t k) {
  return 4 * (2 * uint64_t(m) * uint64_t(k) + 2 * uint64_t(k) * uint64_t(n) + 5 * uint64_t(m) * uint64_t(n)) + 4096;
}
inline std::string admitContractionTile(int64_t m, int64_t n, int64_t k, unsigned registerRows,
                                        unsigned registerColumns, uint64_t plmBytes) {
  std::string tile = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
  if (m <= 0 || n <= 0 || k <= 0)
    return "tile " + tile + " has a size that is not positive";
  if (m > kMaxTileDimension || n > kMaxTileDimension || k > kMaxTileDimension)
    return "tile " + tile + " has a size above " + std::to_string(kMaxTileDimension);
  if (m % registerRows || n % registerColumns)
    return "tile " + std::to_string(m) + "x" + std::to_string(n) + " is not a multiple of the " +
           std::to_string(registerRows) + "x" + std::to_string(registerColumns) + " register block of " +
           std::to_string(registerRows * registerColumns) + " lanes";
  if (contractionTileBytes(m, n, k) > plmBytes)
    return "tile " + tile + " needs " + std::to_string(contractionTileBytes(m, n, k)) +
           " bytes of local storage, above the budget of " + std::to_string(plmBytes);
  return "";
}

/// Longest row of the addition engine, and the storage of a row tile of `columns` elements: three arrays of two
/// slots, FP32.
constexpr int64_t kMaxAdditionRow = 4096;
inline std::string admitAdditionTile(int64_t columns, uint64_t plmBytes) {
  if (columns <= 0)
    return "addition tile of " + std::to_string(columns) + " elements is not positive";
  if (columns > kMaxAdditionRow)
    return "addition tile of " + std::to_string(columns) + " elements exceeds the " +
           std::to_string(kMaxAdditionRow) + "-element row of the engine";
  if (uint64_t(columns) * 24 > plmBytes)
    return "addition tile of " + std::to_string(columns) + " elements needs " + std::to_string(columns * 24) +
           " bytes of local storage, above the budget of " + std::to_string(plmBytes);
  return "";
}
} // namespace mlir::sodap
#endif
