add_mlir_dialect_library(MLIRSODAPDataflowTransforms
        BindDims.cpp
        CopyToDMA.cpp
        LoadStore.cpp
        MergeTasks.cpp
        DecoupleReadRequests.cpp
        PingPong.cpp
        Schedule.cpp
        GuardReads.cpp
  Tails.cpp
        ReportLCSCost.cpp
        InferTopInterface.cpp
        NodesToFunc.cpp
        TasksToNodes.cpp
        TilesToLLVM.cpp

        ADDITIONAL_HEADER_DIRS
        ${PROJECT_SOURCE_DIR}/include/sodap/Dialect/Dataflow/Transforms

        DEPENDS
        SODAPDataflowTransformsPassesIncGen

        LINK_LIBS PUBLIC
        MLIRSODAPDataflow
        MLIRIR
        MLIRPass
        MLIRAnalysis
        MLIRFuncDialect
        MLIRAffineDialect
        MLIRArithDialect
        MLIRLinalgDialect
        MLIRMemRefDialect
        MLIRSCFDialect
        MLIRDialectUtils
        MLIRTransforms
        )
