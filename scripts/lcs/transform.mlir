// Schedules for scripts/tosa_to_lcs.sh: the compiler picks the entry, @tasks in single-kernel mode, @tasks_gemm,
// @tasks_conv or @tasks (addition) in reusable mode (SelectKernelTiles.cpp). Each tiles its tasks with @tile_tasks.
module attributes {transform.with_named_sequence} {
  // The default partition: ops chained through their inits share a task (a
  // fill with the op it initializes), every other linalg op gets its own.
  transform.named_sequence @tasks(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.any_op
    %dispatch = transform.sodap.create_tasks %func : (!transform.any_op) -> !transform.any_op
    transform.include @tile_tasks failures(propagate) (%func) : (!transform.any_op) -> ()
    transform.yield
  }

  // GEMM from LCS_TILES=operators: the matmul with its consumer, the
  // alpha/beta epilogue, in one task, as the measured engine (the fill joins
  // them through its init). Tile sizes [[M, N, K]]: the epilogue's M and N,
  // then K of the fused matmul. The epilogue's loops end at tensor.dim of the
  // untiled matmul: canonicalization folds them to M and N (the shapes are
  // arguments), and the untiled matmul goes.
  transform.named_sequence @tasks_gemm(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.any_op
    %matmul = transform.structured.match ops{["linalg.matmul"]} in %func : (!transform.any_op) -> !transform.any_op
    %consumer = transform.get_consumers_of_result %matmul[0] : (!transform.any_op) -> !transform.any_op
    %compute = transform.merge_handles %matmul, %consumer : !transform.any_op
    %dispatch = transform.sodap.create_tasks %func groups(%compute)
        : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.include @tile_tasks failures(propagate) (%func) : (!transform.any_op) -> ()
    transform.apply_patterns to %func {
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.yield
  }

  // One source direct-convolution contraction and its scalar epilogue.
  // The shared tiler creates the loop nest and fuses bias/activation.
  transform.named_sequence @tasks_conv(%root: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.any_op
    %compute = transform.structured.match ops{["linalg.generic"]} in %func : (!transform.any_op) -> !transform.any_op
    %dispatch = transform.sodap.create_tasks %func groups(%compute)
        : (!transform.any_op, !transform.any_op) -> !transform.any_op
    transform.include @tile_tasks failures(propagate) (%func) : (!transform.any_op) -> ()
    transform.apply_patterns to %func {
      transform.apply_patterns.canonicalization
    } : !transform.any_op
    transform.yield
  }

  // Each task gets its own nest, its sizes from the cost model (64 KiB of
  // buffers; a DMA request 64 cycles, a word 1). LCS_TILE_SIZES and
  // LCS_PLM_BYTES, LCS_DMA_REQUEST_CYCLES, LCS_DMA_WORD_CYCLES in
  // tosa_to_lcs.sh replace these attributes.
  // fold_tensor_empty shrinks the private tensor.empty to tiles; its pattern
  // driver also removes the untiled ops left dead by the fusion.
  transform.named_sequence @tile_tasks(%func: !transform.any_op {transform.readonly}) {
    %tasks = transform.structured.match ops{["dataflow.task"]} in %func : (!transform.any_op) -> !transform.any_op
    transform.sodap.tile_and_fuse %tasks {plm_bytes = 65536 : i64, dma_request_cycles = 64 : i64, dma_word_cycles = 1 : i64} : !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.tensor.fold_tensor_empty
    } : !transform.any_op
    transform.yield
  }
}
