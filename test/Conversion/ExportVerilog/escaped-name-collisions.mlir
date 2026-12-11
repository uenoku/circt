// RUN: circt-opt %s -export-verilog -verify-diagnostics -o /dev/null | FileCheck %s --strict-whitespace

module attributes {circt.loweringOptions = "locationInfoStyle=none"} {
  // Reserving either spelling blocks both, without consuming suffixes twice.
  sv.reserve_names ["plain", "\\plain", "\\escaped", "wire"]

  // CHECK-LABEL: module plain_0();
  hw.module @plain() {}

  // CHECK-LABEL: module \plain_1 ();
  hw.module @"\\plain"() {}

  // CHECK-LABEL: module escaped_0();
  hw.module @escaped() {}

  // CHECK-LABEL: module \escaped_1 ();
  hw.module @"\\escaped"() {}

  // A keyword counter does not reserve the escaped keyword.
  // CHECK-LABEL: module wire_0();
  hw.module @wire() {}

  // CHECK-LABEL: module \wire ();
  hw.module @"\\wire"() {}

  // External declarations may reserve the same name repeatedly.
  hw.module.extern @ext0() attributes {verilogName = "external"}
  hw.module.extern @ext1() attributes {verilogName = "\\external"}
  hw.module.extern @ext2() attributes {verilogName = "\\other"}

  // CHECK-LABEL: module \external_0 ();
  hw.module @"\\external"() {}

  // CHECK-LABEL: module other_0();
  hw.module @other() {}

  // Parameter and already-legalized declaration names also reserve both forms.
  // CHECK-LABEL: module local_names
  // CHECK:       #(parameter P = 0) (
  // CHECK:       input \P_0 ,
  // CHECK-NEXT:        \escaped_0 ,
  // CHECK-NEXT:        plain_0
  // CHECK:       wire \decl ;
  // CHECK-NEXT:  wire decl_0;
  hw.module @local_names<P: i32 = 0>(
      in %p "\\P" : i1, in %e "\\escaped" : i1, in %s "plain" : i1) {
    %decl = sv.wire {hw.verilogName = "\\decl"} : !sv.net<i1>
    %other = sv.wire name "decl" : !sv.net<i1>
  }
}
