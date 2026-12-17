; RUN: circt-translate -import-firrtl %s | FileCheck %s

FIRRTL version 7.0.0
circuit Top:
  class TestClass:
    input first: String
    output result: String
    input second: Integer
    propassign result, first

  extclass RefHolder:
    input ref: AnyRef

  ; CHECK-LABEL: firrtl.module @Top
  public module Top:
    input arg: Integer
    output result: String

    ; CHECK: %[[STR:.+]] = firrtl.string "a"
    ; CHECK: %foo = firrtl.object.create(%[[STR]], %arg) : (!firrtl.string, !firrtl.integer) -> !firrtl.class<@TestClass
    object foo of TestClass(String("a"), arg)
    propassign result, foo.result

    ; CHECK: %[[REF:.+]] = firrtl.object.anyref_cast %foo
    ; CHECK: %holder = firrtl.object.create(%[[REF]]) : (!firrtl.anyref) -> !firrtl.class<@RefHolder
    object holder of RefHolder(foo)
