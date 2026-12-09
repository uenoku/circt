// RUN: circt-translate --import-verilog --emit-bytecode %s | circt-opt | FileCheck %s
// REQUIRES: slang

// CHECK-LABEL: moore.module @Foo
// CHECK: moore.assign
// CHECK: moore.output
module Foo(input bit a, output bit b);
  assign b = a;
endmodule
