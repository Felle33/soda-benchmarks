declare i64 @esp_gemm_open()
define void @forward_kernel() {
  %h = call i64 @esp_gemm_open()
  ret void
}
