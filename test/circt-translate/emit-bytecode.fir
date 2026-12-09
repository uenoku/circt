; RUN: circt-translate --import-firrtl %s | FileCheck %s
; RUN: circt-translate --emit-bytecode=false --import-firrtl %s | FileCheck %s
; RUN: circt-translate --import-firrtl --emit-bytecode %s | circt-opt | FileCheck %s
; RUN: circt-translate --emit-bytecode --import-firrtl %s -o %t.mlirbc
; RUN: %python -c "import sys; assert open(sys.argv[1], 'rb').read(4) == b'ML\xefR'" %t.mlirbc
; RUN: circt-opt %t.mlirbc | FileCheck %s
; RUN: circt-translate --import-firrtl --emit-bytecode -f %s | circt-opt | FileCheck %s
; RUN: circt-translate --import-firrtl --export-firrtl --emit-bytecode %s | FileCheck %s --check-prefix=FIRRTL

FIRRTL version 4.0.0
circuit Foo:
  public module Foo:
    input in: UInt<8>
    output out: UInt<8>
    connect out, in

; CHECK: firrtl.circuit "Foo"
; CHECK: firrtl.module @Foo(in %in: !firrtl.uint<8>, out %out: !firrtl.uint<8>)
; CHECK: firrtl.matchingconnect %out, %in : !firrtl.uint<8>

; FIRRTL: circuit Foo :
; FIRRTL: public module Foo :
; FIRRTL: input in : UInt<8>
; FIRRTL: output out : UInt<8>
; FIRRTL: connect out, in
