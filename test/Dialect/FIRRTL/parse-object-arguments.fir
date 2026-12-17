; RUN: circt-translate -import-firrtl %s | circt-opt | FileCheck %s
; RUN: firtool %s --output-final-mlir=- -o /dev/null | FileCheck %s --check-prefix=OM

FIRRTL version 7.0.0
circuit Top:
  class TestClass:
    input first: String
    output result: String
    input second: String
    input third: String
    propassign result, first

  ; This class name and its adjacent '(' are lexed as one token.
  class String:
    skip

  extclass RefHolder:
    input ref: AnyRef

  ; CHECK-LABEL: firrtl.class private @Client
  ; OM-LABEL: om.class private @Client
  class Client:
    input arg: String
    output result: String
    ; CHECK: %[[TYPED:.+]] = firrtl.string "typed"
    ; CHECK: %[[OTHER:.+]] = firrtl.string "other"
    ; CHECK: %mixed = firrtl.object.create(%arg, %[[TYPED]], %[[OTHER]])
    ; CHECK-NEXT: %[[RESULT:.+]] = firrtl.object.subfield %mixed[result]
    ; CHECK-NEXT: firrtl.propassign %result, %[[RESULT]]
    ; OM: %[[OBJ:.+]] = om.object @TestClass(%basepath, %arg, {{.*}})
    ; OM-NEXT: %[[RESULT:.+]] = om.object.field %[[OBJ]]["result"]
    ; OM-NEXT: om.class.fields %[[RESULT]]
    object mixed of TestClass(arg, String("typed"), String("other"))
    propassign result, mixed.result

  ; CHECK-LABEL: firrtl.module @Top
  public module Top:
    output result: String

    ; CHECK-DAG: %[[A:.+]] = firrtl.string "a"
    ; CHECK-DAG: %[[B:.+]] = firrtl.string "b"
    ; CHECK-DAG: %[[C:.+]] = firrtl.string "c"
    ; CHECK: %foo = firrtl.object.create(%[[A]], %[[B]], %[[C]]) : (!firrtl.string, !firrtl.string, !firrtl.string) -> !firrtl.class<@TestClass(in first: !firrtl.string, out result: !firrtl.string, in second: !firrtl.string, in third: !firrtl.string)>
    ; CHECK-NEXT: %[[RESULT:.+]] = firrtl.object.subfield %foo[result]
    object foo of TestClass(String("a"), String("b"), String("c")) @[constructor.fir 10:5]
    propassign result, foo.result

    ; CHECK: %empty = firrtl.object.create() : () -> !firrtl.class<@String()>
    ; CHECK-NEXT: %[[REF:.+]] = firrtl.object.anyref_cast %empty
    ; CHECK-NEXT: %holder = firrtl.object.create(%[[REF]]) : (!firrtl.anyref) -> !firrtl.class<@RefHolder(in ref: !firrtl.anyref)>
    object empty of String()
    object holder of RefHolder (empty)

    ; CHECK: %legacy = firrtl.object @TestClass(
    object legacy of TestClass
    propassign legacy.first, String("a")
    propassign legacy.second, String("b")
    propassign legacy.third, String("c")
