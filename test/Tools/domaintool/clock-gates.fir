; RUN: firtool %s --domain-mode=check --strip-domain=false --output-final-mlir=%t.mlir -o /dev/null
; RUN: domaintool %t.mlir --module Foo --domain ClockDomain,A,A,synchronous --domain ClockDomain,B,B,synchronous --assign 0 --assign 1 | FileCheck %s
; RUN: sed 's|instance %basepath "Foo/gate:Gate"|reference %basepath "Foo>a"|' %t.mlir | not domaintool --module Foo --domain ClockDomain,A,A,synchronous --domain ClockDomain,B,B,synchronous --assign 0 --assign 1 2>&1 | FileCheck %s --check-prefix=ERROR
; RUN: sed 's|frozenpath_create instance %basepath "Foo/gate:Gate"|frozenpath_empty|' %t.mlir | not domaintool --module Foo --domain ClockDomain,A,A,synchronous --domain ClockDomain,B,B,synchronous --assign 0 --assign 1 2>&1 | FileCheck %s --check-prefix=ERROR
; RUN: not domaintool %t.mlir --module Foo --domain ClockDomain,A,A 2>&1 | FileCheck %s --check-prefix=MISSING

FIRRTL version 7.0.0
circuit Foo:
  domain ClockDomain:
    name: String
    source: String
    clockGates: Registry<Path>
    relationship: String

  extmodule Gate:
    defname = Gate

  module Child:
    inst gate of Gate

  public module Foo:
    input A: Domain of ClockDomain
    input B: Domain of ClockDomain
    input a: Clock domains [A]
    input b: Clock domains [B]

    inst gate of Gate
    inst child of Child

    registry_insert A.clockGates, path("OMInstanceTarget:~Foo|Foo/gate:Gate")
    registry_insert A.clockGates, path("OMInstanceTarget:~Foo|Foo/child:Child/gate:Gate")

; CHECK:        "name_pattern": "A",
; CHECK-NEXT:   "define_period": "A_PERIOD",
; CHECK-NEXT:   "clock_gates": [
; CHECK-NEXT:     "gate",
; CHECK-NEXT:     "child/gate"
; CHECK-NEXT:   ],
; CHECK-NEXT:   "clock_relationships": []
; CHECK:        "name_pattern": "B",
; CHECK-NEXT:   "define_period": "B_PERIOD",
; CHECK-NEXT:   "clock_relationships": []

; ERROR: error: expected clock gate path to target an instance
; MISSING: error: actual parameter list length (4) does not match formal parameter list length (5)
