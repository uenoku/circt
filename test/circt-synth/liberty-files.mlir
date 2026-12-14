// RUN: circt-synth %s --until-before mapping --liberty-files %S/Inputs/liberty-file.lib,%S/Inputs/liberty-file2.lib | FileCheck %s

// CHECK: module {
// CHECK: hw.module @top
// CHECK: module attributes {synth.liberty.library = {args = ["testlib"]
// CHECK: hw.module @LIBINV
// CHECK: module attributes {synth.liberty.library = {args = ["dummy2"]
// CHECK: hw.module @LIBBUF
// CHECK-SAME: synth.liberty.pin = {capacitance = 2.500000e-01 : f64}

hw.module @top(in %a : i1, out y : i1) {
  hw.output %a : i1
}
