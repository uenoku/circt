// RUN: circt-opt %s -export-verilog -verify-diagnostics -o /dev/null | FileCheck %s

// Strings saved for a buffered expression must stay alive until printed, even
// when the expression wraps and more strings (e.g. location comments) are
// saved before the rest of the expression is printed.

module attributes {circt.loweringOptions = "emittedLineLength=40"} {
  // CHECK-LABEL: module WrappedExpr(
  // CHECK:       assign o =
  // CHECK-NEXT:    a[0] ^ a[1] ^ a[2] ^ a[3] ^ a[4]
  // CHECK-NEXT:    ^ a[5] ^ a[6] ^ a[7];
  hw.module @WrappedExpr(in %a : i8, out o : i1) {
    %0 = comb.extract %a from 0 : (i8) -> i1
    %1 = comb.extract %a from 1 : (i8) -> i1
    %2 = comb.extract %a from 2 : (i8) -> i1
    %3 = comb.extract %a from 3 : (i8) -> i1
    %4 = comb.extract %a from 4 : (i8) -> i1
    %5 = comb.extract %a from 5 : (i8) -> i1
    %6 = comb.extract %a from 6 : (i8) -> i1
    %7 = comb.extract %a from 7 : (i8) -> i1
    %x = comb.xor %0, %1, %2, %3, %4, %5, %6, %7 : i1
    hw.output %x : i1
  }
}
