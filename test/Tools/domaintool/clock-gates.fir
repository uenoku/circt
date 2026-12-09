; RUN: firtool %s --domain-mode=check --strip-domain=false --output-final-mlir=%t.mlir -o /dev/null
; RUN: domaintool %t.mlir --module Foo --domain 'ClockDomain,A,A,[],synchronous' --domain 'ClockDomain,B,B,[],synchronous' --assign 0 --assign 1 | FileCheck %s

FIRRTL version 7.0.0
circuit Foo:
  domain ClockDomain:
    name: String
    source: String
    clockGates: Registry<Path>
    relationship: String

  module ClockGate:
    input A: Domain of ClockDomain

    ; Register this instance, regardless of where ClockGate is instantiated.
    registry_insert A.clockGates, path("OMInstanceTarget:~Foo|ClockGate")

  module Child:
    input A: Domain of ClockDomain

    inst gate of ClockGate
    domain_define gate.A = A

  public module Foo:
    input A: Domain of ClockDomain
    input B: Domain of ClockDomain
    input a: Clock domains [A]
    input b: Clock domains [B]

    inst gate of ClockGate
    domain_define gate.A = A
    inst child of Child
    domain_define child.A = A

; CHECK:        "name_pattern": "A",
; CHECK-NEXT:   "define_period": "A_PERIOD",
; CHECK-NEXT:   "clock_gates": [
; CHECK-NEXT:     "child/gate",
; CHECK-NEXT:     "gate"
; CHECK-NEXT:   ],
; CHECK-NEXT:   "clock_relationships": []
; CHECK:        "name_pattern": "B",
; CHECK-NEXT:   "define_period": "B_PERIOD",
; CHECK-NEXT:   "clock_relationships": []
