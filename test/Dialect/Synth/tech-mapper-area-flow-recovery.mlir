// RUN: circt-opt --synth-tech-mapper='strategy=area test max-cuts-per-root=8' %s | FileCheck %s --check-prefix=AREA
// RUN: circt-opt --synth-tech-mapper='strategy=timing test max-cuts-per-root=8' %s | FileCheck %s --check-prefix=TIMING

hw.module @and2(in %a : i1, in %b : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.0 : f64, arcs = [#synth.linear_timing_arc<1, 0, #synth.polarity<positive>>, #synth.linear_timing_arc<1, 0, #synth.polarity<positive>>]>} {
  %y = synth.aig.and_inv %a, %b : i1
  hw.output %y : i1
}

hw.module @and2_inverted(in %a : i1, in %b : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.0 : f64, arcs = [#synth.linear_timing_arc<5, 0, #synth.polarity<negative>>, #synth.linear_timing_arc<1, 0, #synth.polarity<positive>>]>} {
  %y = synth.aig.and_inv not %a, %b : i1
  hw.output %y : i1
}

hw.module @and3_inverted(in %a : i1, in %b : i1, in %c : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 0.75 : f64, arcs = [#synth.linear_timing_arc<1, 0, #synth.polarity<negative>>, #synth.linear_timing_arc<1, 0, #synth.polarity<negative>>, #synth.linear_timing_arc<1, 0, #synth.polarity<positive>>]>} {
  %ab = synth.aig.and_inv %a, %b : i1
  %y = synth.aig.and_inv not %ab, %c : i1
  hw.output %y : i1
}

hw.module @and3(in %a : i1, in %b : i1, in %c : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.75 : f64, arcs = [#synth.linear_timing_arc<1, 0, #synth.polarity<positive>>, #synth.linear_timing_arc<1, 0, #synth.polarity<positive>>, #synth.linear_timing_arc<1, 0, #synth.polarity<positive>>]>} {
  %ab = synth.aig.and_inv %a, %b : i1
  %y = synth.aig.and_inv %ab, %c : i1
  hw.output %y : i1
}

// The first output absorbs %ab. The second output must pay the full cost of
// keeping %ab in the selected cover and therefore switches to @and3.
// AREA-LABEL: hw.module @mapped_fanout(
// AREA-NEXT: %[[X:.*]] = hw.instance {{.*}} @and3_inverted({{.*}} {test.arrival_times = [1]}
// AREA-NEXT: %[[Y:.*]] = hw.instance {{.*}} @and3({{.*}} {test.arrival_times = [1]}
// AREA-NEXT: hw.output %[[X]], %[[Y]]
hw.module @mapped_fanout(in %a : i1, in %b : i1, in %c : i1, in %d : i1,
                         out x : i1, out y : i1) {
  %ab = synth.aig.and_inv %a, %b : i1
  %x = synth.aig.and_inv %c, not %ab : i1
  %y = synth.aig.and_inv %ab, %d : i1
  hw.output %x, %y : i1, i1
}

// The concat observes %ab through a buffer alias. Its use makes the two-input
// implementation of the second output cheaper in the selected cover.
// AREA-LABEL: hw.module @observed_fanout(
// AREA-NEXT: %[[AB:.*]] = hw.instance {{.*}} @and2(
// AREA-NEXT: %[[X:.*]] = hw.instance {{.*}} @and3_inverted(
// AREA-NEXT: %[[Y:.*]] = hw.instance {{.*}} @and2({{.*}}%[[AB]]{{.*}} {test.arrival_times = [2]}
// AREA-NEXT: %[[ALIAS:.*]] = synth.aig.and_inv %[[AB]]
// AREA-NEXT: %[[OBS:.*]] = comb.concat %[[ALIAS]], %d
// AREA-NEXT: hw.output %[[X]], %[[Y]], %[[OBS]]
hw.module @observed_fanout(in %a : i1, in %b : i1, in %c : i1, in %d : i1,
                            out x : i1, out y : i1, out observed : i2) {
  %ab = synth.aig.and_inv %a, %b : i1
  %x = synth.aig.and_inv %c, not %ab : i1
  %y = synth.aig.and_inv %ab, %d : i1
  %alias = synth.aig.and_inv %ab : i1
  %observed = comb.concat %alias, %d : i1, i1
  hw.output %x, %y, %observed : i1, i1, i2
}

hw.module @xor2(in %a : i1, in %b : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 1.0 : f64, arcs = [#synth.linear_timing_arc<2, 0, #synth.polarity<positive>>, #synth.linear_timing_arc<2, 0, #synth.polarity<positive>>]>} {
  %y = synth.xor_inv %a, %b : i1
  hw.output %y : i1
}

hw.module @xor3(in %a : i1, in %b : i1, in %c : i1, out y : i1) attributes {synth.mapping_cost = #synth.mapping_cost<area = 3.0 : f64, arcs = [#synth.linear_timing_arc<3, 0, #synth.polarity<positive>>, #synth.linear_timing_arc<3, 0, #synth.polarity<positive>>, #synth.linear_timing_arc<3, 0, #synth.polarity<positive>>]>} {
  %ab = synth.xor_inv %a, %b : i1
  %y = synth.xor_inv %ab, %c : i1
  hw.output %y : i1
}

// The area-saving two-cell cut would miss the only output's deadline of 3.
// TIMING-LABEL: hw.module @critical(
// TIMING-NEXT: %[[Y:.*]] = hw.instance {{.*}} @xor3({{.*}} {test.arrival_times = [3]}
// TIMING-NEXT: hw.output %[[Y]]
hw.module @critical(in %a : i1, in %b : i1, in %c : i1, out y : i1) {
  %ab = synth.xor_inv %a, %b : i1
  %y = synth.xor_inv %ab, %c : i1
  hw.output %y : i1
}

// The XOR drives the slow pin of @and2_inverted. Its required time is 8 - 5
// even though it is the second cut input. The concat is the only observed use.
// TIMING-LABEL: hw.module @permuted_required_time(
// TIMING-NEXT: %[[XOR:.*]] = hw.instance {{.*}} @xor3({{.*}} {test.arrival_times = [3]}
// TIMING-NEXT: %[[AND:.*]] = hw.instance {{.*}} @and2_inverted(a: %[[XOR]]: i1, b: %p: i1) -> (y: i1) {test.arrival_times = [8]}
// TIMING-NEXT: %[[OBS:.*]] = comb.concat %[[AND]], %p
// TIMING-NEXT: hw.output %[[OBS]]
hw.module @permuted_required_time(in %p : i1, in %a : i1, in %b : i1, in %c : i1,
                                 out observed : i2) {
  %ab = synth.xor_inv %a, %b : i1
  %xor = synth.xor_inv %ab, %c : i1
  %and = synth.aig.and_inv %p, not %xor : i1
  %observed = comb.concat %and, %p : i1, i1
  hw.output %observed : i2
}

// A four-input XOR sets the deadline to 4. The second output can now replace
// its area-3 cell with two area-1 cells and still arrive by the same deadline.
// TIMING-LABEL: hw.module @slack(
// TIMING-NEXT: hw.instance {{.*}} @xor2({{.*}} {test.arrival_times = [2]}
// TIMING-NEXT: hw.instance {{.*}} @xor2({{.*}} {test.arrival_times = [2]}
// TIMING-NEXT: %[[X:.*]] = hw.instance {{.*}} @xor2({{.*}} {test.arrival_times = [4]}
// TIMING-NEXT: %[[IN:.*]] = hw.instance {{.*}} @xor2({{.*}} {test.arrival_times = [2]}
// TIMING-NEXT: %[[Y:.*]] = hw.instance {{.*}} @xor2({{.*}}%[[IN]]{{.*}} {test.arrival_times = [4]}
// TIMING-NEXT: hw.output %[[X]], %[[Y]]
hw.module @slack(in %a : i1, in %b : i1, in %c : i1, in %d : i1,
                  in %e : i1, in %f : i1, in %g : i1, out x : i1, out y : i1) {
  %ab = synth.xor_inv %a, %b : i1
  %cd = synth.xor_inv %c, %d : i1
  %x = synth.xor_inv %ab, %cd : i1
  %ef = synth.xor_inv %e, %f : i1
  %y = synth.xor_inv %ef, %g : i1
  hw.output %x, %y : i1, i1
}
