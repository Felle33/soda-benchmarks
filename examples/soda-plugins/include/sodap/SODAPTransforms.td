//===-- SODAPTransforms.td - SODAP transform dialect ops ---*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines SODAP transform dialect extension operations.
//
//===----------------------------------------------------------------------===//

#ifndef SODAP_TRANSFORMS
#define SODAP_TRANSFORMS

include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/Dialect/Transform/IR/TransformTypes.td"
include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def TagOpsOp : Op<Transform_Dialect, "sodap.tag_ops",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Tags payload operations with an incrementing unique ID";
  let description = [{
    For each payload operation associated with the handle, sets a `uid` string
    attribute of the form `<prefix>_<N>`, where `<prefix>` is provided as an
    attribute and `<N>` is an ever-increasing counter starting from 0.

    The counter increments in the order the payload operations appear in the
    handle's association list.

    Only reads the operand. Modifies the payload.
  }];

  let arguments = (ins
    TransformHandleTypeInterface:$target,
    StrAttr:$prefix);

  let results = (outs);

  let assemblyFormat = "$target `,` $prefix attr-dict `:` type($target)";
}

def TileAndFuseOp : Op<Transform_Dialect, "sodap.tile_and_fuse",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Tiles the nest of each result of a task, by iterator type";
  let description = [{
    Takes tasks on tensors (`dataflow.task`, from
    `transform.sodap.create_tasks`), each tiled on its own. For each linalg
    op producing a value the task yields:

    - tiles its parallel dims by the tile and fuses its producers, as
      `transform.structured.fuse` does, so a fill lands in the parallel loops.
      Only producers in the task are fused: the task's inputs (function
      arguments, constants, other tasks' results) and the edge it writes
      (a `bufferization.alloc_tensor` in the dispatch) are not tileable ops;
    - then, in that nest, tiles the reduction dims of every linalg op having
      some by the tile, as `transform.structured.tile_using_for` does, so
      the accumulator stays across the reduction loop.

    The tile sizes are given by exactly one of:

    - `max_tile_size`, automatic: one tile T for every loop, the largest
      divisor of the GCD of the loop ranges of every linalg op in the task's
      function that is at most `max_tile_size`: every loop tiles evenly, so
      every tile is static, and every task of the function gets the same
      tile. Loop ranges 60, 70, 80 and `max_tile_size = 10` give 10; 8, 12,
      16 give 4.
    - `tile_sizes`, explicit: one list per yielded op, in the order of the
      targets and then of their yields, each with one size per loop of that
      op in its iteration order, parallel and reduction alike; 0 leaves the
      loop untiled. Every other size must divide its loop range, so every
      tile is static. gemm's fill + matmul, then its epilogue:
      `[[10, 10, 10], [10, 10]]`. A list may go on with one size per
      reduction loop of the producers fused under its op: gemm's matmul and
      epilogue in one task take `[[10, 10, 10]]`, the epilogue's two loops
      then the matmul's reduction. In a tile from `sodap-join-multiple-tiles`
      (`sodap.invocations`) a size need not divide the ranges: the tiles stay
      static and `sodap-dataflow-tails` cuts the transfers at run time. An
      element-wise yielded op (GEMM's epilogue) runs only on the part of its
      tile inside the ranges: on `[0, 0][min(step, ub - iv), ...]` slices of
      its static tiles, inserted back.
    - `plm_bytes`, a cost model: the sizes with the fewest DMA cycles whose
      buffers fit in `plm_bytes` bytes. It models the tasks as
      `sodap-dataflow-load-store` and `sodap-dataflow-copy-to-dma` will cut
      them: every tile of an argument is loaded, and every tile of a result
      stored, at the innermost loop around its reader or writer, as a request
      per row (`dma_request_cycles`) then one word at a time
      (`dma_word_cycles`). Every buffer between tasks counts twice
      (ping-pong); a buffer inside a compute task counts once. Compute is
      left out: the same iterations run whatever the tiles. Each size divides
      its range, every yielded op keeps a tiled parallel loop, and loops whose
      tiles meet in a buffer between two tasks get one size. Every
      combination of divisors is tried.

    The parallel sizes tile the nest, the reduction sizes the reduction:
    `[4, 4, 4]` on parallel-parallel-reduction tiles by `[4, 4, 0]` then
    `[0, 0, 4]`. Every form reports the sizes used as a remark,
    `tile_sizes = [...]`, which given back as `tile_sizes` tiles the same,
    and the model's prediction for them as another,
    `dma_cycles = ..., plm_bytes = ...`.

    #### Return modes

    Returns nothing, and only reads the handle. Fails silenceably, without
    changing the IR, if not exactly one of `max_tile_size`, `tile_sizes` and
    `plm_bytes` is set, no sizes fit in `plm_bytes`, a target is not a `dataflow.task` in a `func.func`, a yielded value
    is not produced by a linalg op with a parallel dim, a loop range in the
    function is dynamic, or `tile_sizes` doesn't fit the yielded ops. Fails
    definitely if tiling fails, or if `tile_sizes` is given and a fused op
    has a reduction loop without a size.
  }];

  let arguments = (ins
    TransformHandleTypeInterface:$target,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$max_tile_size,
    OptionalAttr<ArrayAttr>:$tile_sizes,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$plm_bytes,
    DefaultValuedAttr<I64Attr, "64">:$dma_request_cycles,
    DefaultValuedAttr<I64Attr, "1">:$dma_word_cycles,
    DefaultValuedAttr<I64Attr, "0">:$compute_lanes);

  let results = (outs);

  let assemblyFormat = "$target attr-dict `:` type($target)";
}

// Not PromoteOp: that class is transform.structured.promote, and a second one
// would share its TypeID and never get registered.
def CreateTasksOp : Op<Transform_Dialect, "sodap.create_tasks",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Groups the linalg ops of a function into compute tasks";
  let description = [{
    Takes functions on tensors, before tiling, holding only linalg ops,
    `tensor.empty` and constants. Wraps their linalg ops in one
    `dataflow.dispatch` with one `dataflow.task` per group, just before the
    `func.return`:

    - Ops chained through their inits share a group, so a fill lands with the
      op it initializes. With no `groups`, this is the partition.
    - Each `groups` handle puts its ops, and the ops chained to them, in one
      group. A handle's ops in another function are ignored.

    The tasks follow the order of their dependencies, in program order when
    there is a choice. Each task yields its results used outside it: those
    are the edges. The init each edge is written into, through the chain of
    inits in the task, must be a `tensor.empty`: it becomes a
    `bufferization.alloc_tensor` in the dispatch, right before the task, so
    the edge is allocated there. The other `tensor.empty` inits get a copy in
    the task, and stay private to it. The dispatch yields the returned
    values.

    Constants and function arguments stay outside the dispatch: they are the
    memory edges, for the load tasks.

    #### Return modes

    Returns the dispatch ops. Fails silenceably, without changing the IR, if
    a target is not a `func.func` with one block, holds another kind of op
    or no linalg op, a grouped op is not one of its linalg ops, the groups
    depend on each other, or an edge isn't written into a `tensor.empty`.
  }];

  let arguments = (ins TransformHandleTypeInterface:$target,
                       Variadic<TransformHandleTypeInterface>:$groups);

  let results = (outs TransformHandleTypeInterface:$dispatch);

  let assemblyFormat = [{
    $target (`groups` `(` $groups^ `)`)? attr-dict `:`
    functional-type(operands, results)
  }];
}

#endif // SODAP_TRANSFORMS
