// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl-check-comb-loops))' --split-input-file --verify-diagnostics %s -o /dev/null

// The class copies input to output, and the module feeds output back to input.
// Separate accesses to the same object field must refer to the same graph node.
!Passthrough = !firrtl.class<@Passthrough(in input: !firrtl.string, out output: !firrtl.string)>
firrtl.circuit "ObjectCycle" {
  firrtl.class @Passthrough(in %input: !firrtl.string, out %output: !firrtl.string) {
    firrtl.propassign %output, %input : !firrtl.string
  }

  // expected-error @below {{sample path: ObjectCycle.{obj.input <- obj.output <- obj.input}}}
  firrtl.module @ObjectCycle() {
    %obj = firrtl.object @Passthrough(in input: !firrtl.string, out output: !firrtl.string)
    %input = firrtl.object.subfield %obj[input] : !Passthrough
    %output = firrtl.object.subfield %obj[output] : !Passthrough
    %input_again = firrtl.object.subfield %obj[input] : !Passthrough
    firrtl.propassign %input_again, %output : !firrtl.string
  }
}

// -----

// Inputs are operands, in declaration order, even when outputs are interleaved.
!Passthrough = !firrtl.class<@Passthrough(out output: !firrtl.string, in unused: !firrtl.string, in input: !firrtl.string)>
firrtl.circuit "ObjectCreateCycle" {
  firrtl.class @Passthrough(out %output: !firrtl.string, in %unused: !firrtl.string, in %input: !firrtl.string) {
    firrtl.propassign %output, %input : !firrtl.string
  }

  // expected-error @below {{sample path: ObjectCreateCycle.{feedback <- obj.output <- obj.input <- feedback}}}
  firrtl.module @ObjectCreateCycle() {
    %feedback = firrtl.wire : !firrtl.string
    %constant = firrtl.string "unused"
    %obj = firrtl.object.create(%constant, %feedback) : (!firrtl.string, !firrtl.string) -> !Passthrough
    %output = firrtl.object.subfield %obj[output] : !Passthrough
    firrtl.propassign %feedback, %output : !firrtl.string
  }
}

// -----

// Analyze class bodies themselves, not just the modules instantiating them.
!Passthrough = !firrtl.class<@Passthrough(in input: !firrtl.string, out output: !firrtl.string)>
firrtl.circuit "ClassCycle" {
  firrtl.class @Passthrough(in %input: !firrtl.string, out %output: !firrtl.string) {
    firrtl.propassign %output, %input : !firrtl.string
  }
  // expected-error @below {{detected combinational cycle in a FIRRTL class, sample path: Cyclic.{obj.input <- obj.output <- obj.input}}}
  firrtl.class @Cyclic(out %output: !firrtl.string) {
    %obj = firrtl.object @Passthrough(in input: !firrtl.string, out output: !firrtl.string)
    %input = firrtl.object.subfield %obj[input] : !Passthrough
    %field = firrtl.object.subfield %obj[output] : !Passthrough
    firrtl.propassign %input, %field : !firrtl.string
    firrtl.propassign %output, %field : !firrtl.string
  }
  firrtl.module @ClassCycle() {
    %obj = firrtl.object @Cyclic(out output: !firrtl.string)
  }
}

// -----

// Summarize nested objects bottom-up, including object.create inside a class.
!Passthrough = !firrtl.class<@Passthrough(in input: !firrtl.string, out output: !firrtl.string)>
!Wrapper = !firrtl.class<@Wrapper(in input: !firrtl.string, out output: !firrtl.string)>
firrtl.circuit "NestedObjectCycle" {
  firrtl.class @Passthrough(in %input: !firrtl.string, out %output: !firrtl.string) {
    firrtl.propassign %output, %input : !firrtl.string
  }
  firrtl.class @Wrapper(in %input: !firrtl.string, out %output: !firrtl.string) {
    %obj = firrtl.object.create(%input) : (!firrtl.string) -> !Passthrough
    %field = firrtl.object.subfield %obj[output] : !Passthrough
    firrtl.propassign %output, %field : !firrtl.string
  }
  // expected-error @below {{sample path: NestedObjectCycle.{obj.input <- obj.output <- obj.input}}}
  firrtl.module @NestedObjectCycle() {
    %obj = firrtl.object @Wrapper(in input: !firrtl.string, out output: !firrtl.string)
    %input = firrtl.object.subfield %obj[input] : !Wrapper
    %output = firrtl.object.subfield %obj[output] : !Wrapper
    firrtl.propassign %input, %output : !firrtl.string
  }
}

// -----

// Dependencies through objects must also propagate through module instances.
!Passthrough = !firrtl.class<@Passthrough(in input: !firrtl.string, out output: !firrtl.string)>
firrtl.circuit "ModuleObjectCycle" {
  firrtl.class @Passthrough(in %input: !firrtl.string, out %output: !firrtl.string) {
    firrtl.propassign %output, %input : !firrtl.string
  }
  firrtl.module @Child(in %input: !firrtl.string, out %output: !firrtl.string) {
    %obj = firrtl.object.create(%input) : (!firrtl.string) -> !Passthrough
    %field = firrtl.object.subfield %obj[output] : !Passthrough
    firrtl.propassign %output, %field : !firrtl.string
  }
  // expected-error @below {{sample path: ModuleObjectCycle.{child.input <- child.output <- child.input}}}
  firrtl.module @ModuleObjectCycle() {
    %input, %output = firrtl.instance child @Child(in input: !firrtl.string, out output: !firrtl.string)
    firrtl.propassign %input, %output : !firrtl.string
  }
}

// -----

// Follow fields through a class-typed parameter and a whole-reference assign.
!Value = !firrtl.class<@Value(in input: !firrtl.string, out output: !firrtl.string)>
!Reader = !firrtl.class<@Reader(in obj: !Value, out output: !firrtl.string)>
firrtl.circuit "ClassParameterCycle" {
  firrtl.class @Value(in %input: !firrtl.string, out %output: !firrtl.string) {
    firrtl.propassign %output, %input : !firrtl.string
  }
  firrtl.class @Reader(in %obj: !Value, out %output: !firrtl.string) {
    %field = firrtl.object.subfield %obj[output] : !Value
    firrtl.propassign %output, %field : !firrtl.string
  }
  // expected-error @below {{detected combinational cycle in a FIRRTL module}}
  firrtl.module @ClassParameterCycle() {
    %value = firrtl.object @Value(in input: !firrtl.string, out output: !firrtl.string)
    %wire = firrtl.wire : !Value
    firrtl.propassign %wire, %value : !Value
    %reader = firrtl.object.create(%wire) : (!Value) -> !Reader
    %input = firrtl.object.subfield %value[input] : !Value
    %output = firrtl.object.subfield %reader[output] : !Reader
    firrtl.propassign %input, %output : !firrtl.string
  }
}

// -----

// Class-typed module ports must preserve field-level dependencies too.
!Value = !firrtl.class<@Value(in input: !firrtl.string, out output: !firrtl.string)>
firrtl.circuit "ClassPortCycle" {
  firrtl.class @Value(in %input: !firrtl.string, out %output: !firrtl.string) {
    firrtl.propassign %output, %input : !firrtl.string
  }
  firrtl.module @Child(in %input: !Value, out %output: !Value) {
    firrtl.propassign %output, %input : !Value
  }
  // expected-error @below {{detected combinational cycle in a FIRRTL module}}
  firrtl.module @ClassPortCycle() {
    %feedback = firrtl.wire : !firrtl.string
    %value = firrtl.object.create(%feedback) : (!firrtl.string) -> !Value
    %input, %output = firrtl.instance child @Child(in input: !Value, out output: !Value)
    firrtl.propassign %input, %value : !Value
    %field = firrtl.object.subfield %output[output] : !Value
    firrtl.propassign %feedback, %field : !firrtl.string
  }
}

// -----

// Feeding an output to an unused input is not a cycle. Different object fields
// and different instances of the same class must remain independent.
!Selective = !firrtl.class<@Selective(in unused: !firrtl.string, out constant: !firrtl.string, in input: !firrtl.string, out output: !firrtl.string)>
firrtl.circuit "NoObjectCycle" {
  firrtl.class @Selective(in %unused: !firrtl.string, out %constant: !firrtl.string, in %input: !firrtl.string, out %output: !firrtl.string) {
    %c = firrtl.string "constant"
    firrtl.propassign %constant, %c : !firrtl.string
    firrtl.propassign %output, %input : !firrtl.string
  }
  firrtl.module @NoObjectCycle() {
    %a = firrtl.object @Selective(in unused: !firrtl.string, out constant: !firrtl.string, in input: !firrtl.string, out output: !firrtl.string)
    %unused = firrtl.object.subfield %a[unused] : !Selective
    %constant = firrtl.object.subfield %a[constant] : !Selective
    %input = firrtl.object.subfield %a[input] : !Selective
    %output = firrtl.object.subfield %a[output] : !Selective
    firrtl.propassign %unused, %output : !firrtl.string
    firrtl.propassign %input, %constant : !firrtl.string

    %feedback = firrtl.wire : !firrtl.string
    %b = firrtl.object.create(%feedback, %output) : (!firrtl.string, !firrtl.string) -> !Selective
    %b_output = firrtl.object.subfield %b[output] : !Selective
    firrtl.propassign %feedback, %b_output : !firrtl.string
  }
}

// -----

// Object identity does not depend on initialization of its fields. Self and
// mutual references are valid, including when created with object.create.
!Metadata = !firrtl.class<@Metadata(in peer: !firrtl.anyref, out next: !firrtl.anyref)>
firrtl.circuit "ObjectReferences" {
  firrtl.class @Metadata(in %peer: !firrtl.anyref, out %next: !firrtl.anyref) {
    firrtl.propassign %next, %peer : !firrtl.anyref
  }
  firrtl.module @ObjectReferences() {
    %a = firrtl.object @Metadata(in peer: !firrtl.anyref, out next: !firrtl.anyref)
    %a_ref = firrtl.object.anyref_cast %a : !Metadata
    %a_peer = firrtl.object.subfield %a[peer] : !Metadata
    firrtl.propassign %a_peer, %a_ref : !firrtl.anyref

    %b_peer = firrtl.wire : !firrtl.anyref
    %c_peer = firrtl.wire : !firrtl.anyref
    %b = firrtl.object.create(%b_peer) : (!firrtl.anyref) -> !Metadata
    %c = firrtl.object.create(%c_peer) : (!firrtl.anyref) -> !Metadata
    %b_ref = firrtl.object.anyref_cast %b : !Metadata
    %c_ref = firrtl.object.anyref_cast %c : !Metadata
    firrtl.propassign %b_peer, %c_ref : !firrtl.anyref
    firrtl.propassign %c_peer, %b_ref : !firrtl.anyref
  }
}

// -----

// External classes have no body to analyze.
!External = !firrtl.class<@External(in input: !firrtl.string, out output: !firrtl.string)>
firrtl.circuit "ExternalObjects" {
  firrtl.extclass @External(in input: !firrtl.string, out output: !firrtl.string)
  firrtl.module @ExternalObjects() {
    %obj = firrtl.object @External(in input: !firrtl.string, out output: !firrtl.string)
    %input = firrtl.object.subfield %obj[input] : !External
    %output = firrtl.object.subfield %obj[output] : !External
    firrtl.propassign %input, %output : !firrtl.string
    %other = firrtl.object.create(%output) : (!firrtl.string) -> !External
  }
}
