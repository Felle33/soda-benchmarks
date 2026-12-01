// The serial-tasks schedule in reusable mode: every operator family lowers with one tile slot and the store task
// as coordinator. The overlap schedule keeps two slots.
// REQUIRES: panda
// RUN: rm -rf %t.gemm.serial && mkdir -p %t.gemm.serial && cd %t.gemm.serial && mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-esp-outline{family=gemm lanes=16 plm-bytes=327680})" | mlir-opt --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-reusable-operator-pipeline{family=gemm schedule=serial-tasks lanes=16 transform-file=%S/../../../../../scripts/lcs/transform.mlir directory=%t.gemm.serial})" -o %t.gemm.serial/acc.mlir
// RUN: FileCheck %s --check-prefix=SERIAL --input-file=%t.gemm.serial/dataflow.mlir
// RUN: rm -rf %t.conv.serial && mkdir -p %t.conv.serial && cd %t.conv.serial && mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-esp-outline{family=conv lanes=64 plm-bytes=327680})" | mlir-opt --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-reusable-operator-pipeline{family=conv schedule=serial-tasks lanes=64 transform-file=%S/../../../../../scripts/lcs/transform.mlir directory=%t.conv.serial})" -o %t.conv.serial/acc.mlir
// RUN: FileCheck %s --check-prefix=SERIAL --input-file=%t.conv.serial/dataflow.mlir
// RUN: rm -rf %t.add.serial && mkdir -p %t.add.serial && cd %t.add.serial && mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-esp-outline{family=add lanes=4 plm-bytes=327680})" | mlir-opt --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-reusable-operator-pipeline{family=add schedule=serial-tasks lanes=4 transform-file=%S/../../../../../scripts/lcs/transform.mlir directory=%t.add.serial})" -o %t.add.serial/acc.mlir
// RUN: FileCheck %s --check-prefix=SERIAL --input-file=%t.add.serial/dataflow.mlir
// RUN: rm -rf %t.gemm.overlap && mkdir -p %t.gemm.overlap && cd %t.gemm.overlap && mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-esp-outline{family=gemm lanes=16 plm-bytes=327680})" | mlir-opt --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-reusable-operator-pipeline{family=gemm schedule=overlap lanes=16 transform-file=%S/../../../../../scripts/lcs/transform.mlir directory=%t.gemm.overlap})" -o %t.gemm.overlap/acc.mlir
// RUN: FileCheck %s --check-prefix=OVERLAP --input-file=%t.gemm.overlap/dataflow.mlir

// SERIAL-NOT: memref.alloc() : memref<2x
// SERIAL: memref.alloc() : memref<1x
// SERIAL-NOT: memref.alloc() : memref<2x
// SERIAL: dataflow.task attributes {sodap.serial_coordinator, store}

// OVERLAP: memref.alloc() : memref<2x
// OVERLAP-NOT: sodap.serial_coordinator

module attributes {torch.debug_module_name = "Residual"} {
  func.func @forward(%arg0: tensor<1x3x5x7xf32>) -> tensor<1x7xf32> {
    %0 = "tosa.const"() <{value = dense<[[[0.47194171, -0.400758982, -0.391378284, 0.478067815, 0.0512843132, 0.205197155, -4.826200e-01], [0.263949931, 0.018368423, -0.490041852, 0.0427752733, 0.167109966, -0.282284915, 0.209860742], [-0.191042483, -0.0496619344, 0.478788376, 0.34600544, 1.927340e-02, -0.216735184, -0.206013739], [0.285675883, 0.47299403, -0.446653247, 0.353975236, -0.147778928, 0.0465914607, -0.0231597424]]]> : tensor<1x4x7xf32>}> : () -> tensor<1x4x7xf32>
    %1 = "tosa.const"() <{value = dense<"0xF0F320BD6EA5AF3DDB4F073DDEC994BD20B08EBD38389B3D9B82173DCB1C133D3B3BCBBD6EC8A4BD2348E1BDDB65683D6B6284BC802090BC50FD713D36B6BDBD10B7103EF61AC93DC052373C00FCBE3B08F191BD86B8473DEB2534BD0BDEEABC884128BE603449BDE014CFBD8B838A3D76D9153D0707203E0818DF3DF0680C3D6F07133EFB6715BEC394843D1CF80FBE160D55BD8B1C44BD6BDBC5BC904CB33DA0E794BC36539CBC0EB5BC3DC6D1633DB39BDE3D0285203EFED5CE3D5B1D1DBD5CF928BEBF560DBE0E00D83D563B6FBCE02BDA3CD6E0DC3DC8DDB93D78DEF13D0B7D85BDB3C4183E4003443C16F723BC38C2213E433096BD4F170B3ED8E694BD0C9F083E3095423D94750ABE8B4D04BDECD817BE4E6CC7BD4EF8C6BD63E11EBE080611BED604E93C52BB14BE3A1C11BE20ACBCBC0B4B553DE63E14BE5659F63A06CFCEBD23CC26BEE84E9BBDF670AA3C66B0353DD03BD23D5E12B43DD60C063DA64B02BEE3F0933DAB9A1D3EFC9F1EBEA4900DBEC6C626BE37390B3ED20E223EE6BA893D2F8511BE9631B13D4B04253E90707BBDBE0AFABDEB3D4CBC98E38C3D7006103D8B243CBDEB3D963C7A0F163EA0C2A7BDA009843C18169ABDA024A2BD60FCD73DF6623FBDDAC407BE763D85BD2387E7BD1649493C4B15C13C98028EBD9671903D9E78E43D86DA84BDD0E9ECBD678807BE66AD693DE82E9A3D60A8E8BCCBF177BDAB164EBC4E74043EAB02903ACB02E1BC40D532BD03AEF6BD00B3DD3BA6B315BDDE2EA5BD73C228BE1B0233BDF089A1BDFB6BF1BDCBC4F13DBE9DB2BD"> : tensor<4x3x3x4xf32>}> : () -> tensor<4x3x3x4xf32>
    %2 = "tosa.const"() <{value = dense<"0xB3B1383ECF13363EABA1B43D9296ECBD6FBBC6BD552BDBBC74BE153EA1DFA1BDAD4BB0BD06B47F3DDEC43ABEACF66FBD86C6DFBD1CF321BE17E1A03C291616BE5F3197BB88B8B4BD5B045ABD013123BEB5C3803D687E3EBE892A013D62DBC1BD1C130A3EB07642BE38E8263ECD077B3CF80128BE3E5FBEBCBB3518BE3D1D46BC262C773DDB2518BD312CE3BDC54303BE59B0223EE5CC233E320B71B96EDC303EEB4641BC83DBA43D14532D3EA51FB83B1943253D8AEB3D3EE51ADFBD6BD0E4BB6DAD50BD739FEEBD87B4B63DB33ADABDCAA343BE213C15BE625035BECAE6273D3D0DB93D4C9C08BE5BA764BD5105C63D841DE1BCB82ECABD60CDC2BD3251B7BC5562DC3DE909043D87141E3D421CBE3D84E977BD5663D4BC2596A63D7316AEBDE3A8063DACFC463D6E0138BE020D243ECD37F5BD353FAFBD8B99233D7F36FFBCA64998BDFD930DBE90E43FBEE601B43DA92F133DC46AE53C7F70B43D8492313ED6BBACBD6E6C433EE963693D72C4E53AED7EE2BD9EFC983DAC050DBED6E08CBDDD89843CABAB123EB81ECF3DE31EFF3D67ECB8BD91A6653DD29285BCFFB5FF3D394693BC3F0B8D3C4E87863DFB82FDBB"> : tensor<4x3x3x3xf32>}> : () -> tensor<4x3x3x3xf32>
    %3 = "tosa.const"() <{value = dense<[0.0210952275, -0.522775769, 0.145071596, 0.219112352]> : tensor<4xf32>}> : () -> tensor<4xf32>
    %4 = "tosa.const"() <{value = dense<[-0.00744412374, -0.160246655, -0.15848653, 0.0231459346]> : tensor<4xf32>}> : () -> tensor<4xf32>
    %5 = "tosa.const"() <{value = dense<[0.0744957253, 0.15366973, -0.103863738, -0.186151549]> : tensor<4xf32>}> : () -> tensor<4xf32>
    %6 = "tosa.const"() <{value = dense<[0, 2, 3, 1]> : tensor<4xi32>}> : () -> tensor<4xi32>
    %7 = "tosa.const"() <{value = dense<[[-0.21220082, 0.399986863, -0.261997104, 0.237382948, -0.411123157, -0.108484089, -0.247853339]]> : tensor<1x7xf32>}> : () -> tensor<1x7xf32>
    %8 = "tosa.const"() <{value = dense<[[[[0.168584168, 0.312053353, 0.399411052]]], [[[-0.0716557577, 0.013491177, -0.505805194]]], [[[0.0199882369, 0.379584342, -0.243061289]]], [[[0.351541102, -0.002431812, -0.435100436]]]]> : tensor<4x1x1x3xf32>}> : () -> tensor<4x1x1x3xf32>
    %9 = tosa.transpose %arg0, %6 : (tensor<1x3x5x7xf32>, tensor<4xi32>) -> tensor<1x5x7x3xf32>
    %10 = tosa.conv2d %9, %2, %5 {dilation = array<i64: 1, 1>, pad = array<i64: 1, 1, 1, 1>, stride = array<i64: 1, 1>} : (tensor<1x5x7x3xf32>, tensor<4x3x3x3xf32>, tensor<4xf32>) -> tensor<1x5x7x4xf32>
    %11 = tosa.clamp %10 {max_fp = 3.40282347E+38 : f32, max_int = 2147483647 : i64, min_fp = 0.000000e+00 : f32, min_int = 0 : i64} : (tensor<1x5x7x4xf32>) -> tensor<1x5x7x4xf32>
    %12 = tosa.conv2d %11, %1, %4 {dilation = array<i64: 1, 1>, pad = array<i64: 1, 1, 1, 1>, stride = array<i64: 1, 1>} : (tensor<1x5x7x4xf32>, tensor<4x3x3x4xf32>, tensor<4xf32>) -> tensor<1x5x7x4xf32>
    %13 = tosa.conv2d %9, %8, %3 {dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>} : (tensor<1x5x7x3xf32>, tensor<4x1x1x3xf32>, tensor<4xf32>) -> tensor<1x5x7x4xf32>
    %14 = tosa.add %12, %13 : (tensor<1x5x7x4xf32>, tensor<1x5x7x4xf32>) -> tensor<1x5x7x4xf32>
    %15 = tosa.clamp %14 {max_fp = 3.40282347E+38 : f32, max_int = 2147483647 : i64, min_fp = 0.000000e+00 : f32, min_int = 0 : i64} : (tensor<1x5x7x4xf32>) -> tensor<1x5x7x4xf32>
    %16 = tosa.avg_pool2d %15 {acc_type = f32, kernel = array<i64: 5, 7>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 5, 7>} : (tensor<1x5x7x4xf32>) -> tensor<1x1x1x4xf32>
    %17 = tosa.reshape %16 {new_shape = array<i64: 1, 1, 4>} : (tensor<1x1x1x4xf32>) -> tensor<1x1x4xf32>
    %18 = tosa.matmul %17, %0 : (tensor<1x1x4xf32>, tensor<1x4x7xf32>) -> tensor<1x1x7xf32>
    %19 = tosa.reshape %18 {new_shape = array<i64: 1, 7>} : (tensor<1x1x7xf32>) -> tensor<1x7xf32>
    %20 = tosa.add %19, %7 : (tensor<1x7xf32>, tensor<1x7xf32>) -> tensor<1x7xf32>
    return %20 : tensor<1x7xf32>
  }
}

