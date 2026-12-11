// RUN: circt-opt %s -export-verilog -verify-diagnostics -o /dev/null | FileCheck %s --strict-whitespace

module attributes {circt.loweringOptions = "locationInfoStyle=none"} {

  // Issue #8566: Escaped port names and expressions.
  // CHECK-LABEL: module aiger_top(
  // CHECK-NEXT:    input  \a[0] ,
  // CHECK-NEXT:           \a[1] ,
  // CHECK-NEXT:           \b[0] ,
  // CHECK-NEXT:           \b[1] ,
  // CHECK-NEXT:    output \c[0] ,
  // CHECK-NEXT:           \c[1]
  // CHECK-NEXT:  );
  // CHECK:         assign \c[0] = ~\b[1] & ~\a[1] ;
  // CHECK-NEXT:    assign \c[1] = ~\b[1] & ~\a[1] ;
  // CHECK-NEXT:  endmodule
  hw.module @aiger_top(in %a5B05D "\\a[0]" : i1, in %a5B15D "\\a[1]" : i1,
                       in %b5B05D "\\b[0]" : i1, in %b5B15D "\\b[1]" : i1,
                       out "\\c[0]" : i1, out "\\c[1]" : i1) {
    %true = hw.constant true
    %0 = comb.xor bin %b5B15D, %true : i1
    %1 = comb.xor bin %a5B15D, %true : i1
    %2 = comb.and bin %0, %1 : i1
    %true_0 = hw.constant true
    %3 = comb.xor bin %b5B15D, %true_0 : i1
    %4 = comb.xor bin %a5B15D, %true_0 : i1
    %5 = comb.and bin %3, %4 : i1
    hw.output %2, %5 : i1, i1
  }

  // Escaped names containing `::` still need terminating whitespace.
  // CHECK-LABEL: module colon_names(
  // CHECK-NEXT:    input  \a::b ,
  // CHECK-NEXT:    output \o::p
  // CHECK-NEXT:  );
  // CHECK:         assign \o::p = \a::b ^ \a::b ;
  hw.module @colon_names(in %a "\\a::b" : i1, out "\\o::p" : i1) {
    %0 = comb.xor %a, %a : i1
    hw.output %0 : i1
  }

  // Escaped package, typedef, and enum names.
  // CHECK-LABEL: package \pkg[0] ;
  // CHECK-NEXT:      typedef logic [7:0] \t[0] ;
  // CHECK-NEXT:      typedef enum bit [0:0] {\E[0]_e0 , \E[0]_e1 } \E[0] ;
  // CHECK-NEXT:  endpackage
  sv.package @"\\pkg[0]" {
    hw.typedecl @t, "\\t[0]" : i8
    hw.typedecl @E, "\\E[0]" : !hw.enum<e0, e1>
  }

  // Escaped interface, signal, and modport names.
  // CHECK-LABEL: interface \if[0] ;
  // CHECK-NEXT:    logic [3:0] \sig[0] ;
  // CHECK-NEXT:    modport \mp[0] (input \sig[0] );
  // CHECK-NEXT:  endinterface
  sv.interface @"\\if[0]" {
    sv.interface.signal @"\\sig[0]" : i4
    sv.interface.modport @"\\mp[0]" (input @"\\sig[0]")
  }

  // Escaped empty module.
  // CHECK-LABEL: module \empty[0] ();
  // CHECK-NEXT:  endmodule
  hw.module @"\\empty[0]"() {
  }

  // Escaped module, parameter, port, and parameterized width expressions.
  // CHECK-LABEL: module \sub[0]
  // CHECK-NEXT:    #(parameter [3:0] \P[0] = 4,
  // CHECK-NEXT:      parameter       \N[0] = 8) (
  // CHECK-NEXT:    input  [3:0]         \in[0] ,
  // CHECK-NEXT:                         \in[1] [0:1],
  // CHECK-NEXT:    input  [\N[0] - 1:0] \x[0] ,
  // CHECK-NEXT:    input  [\N[0] :0]    \y[0] ,
  // CHECK-NEXT:    output [3:0]         \out[0] ,
  // CHECK-NEXT:    output [31:0]        \out[1]
  // CHECK-NEXT:  );
  // CHECK:         assign \out[0] = \in[0] + \P[0] ;
  // CHECK-NEXT:    assign \out[1] = $clog2($unsigned(\N[0] )) + \N[0] + 1;
  // CHECK-NEXT:  endmodule
  hw.module @"\\sub[0]"<"\\P[0]": i4 = 4, "\\N[0]": i32 = 8>(
      in %in0 "\\in[0]" : i4,
      in %in1 "\\in[1]" : !hw.uarray<2xi4>,
      in %x "\\x[0]" : !hw.int<#hw.param.decl.ref<"\\N[0]">>,
      in %y "\\y[0]" : !hw.int<#hw.param.expr.add<1, #hw.param.decl.ref<"\\N[0]">>>,
      out "\\out[0]" : i4,
      out "\\out[1]" : i32) {
    %p = hw.param.value i4 = #hw.param.decl.ref<"\\P[0]">
    %0 = comb.add %in0, %p : i4
    %cl = hw.param.value i32 = #hw.param.expr.clog2<#hw.param.decl.ref<"\\N[0]">>
    %p1 = hw.param.value i32 = #hw.param.expr.add<1, #hw.param.decl.ref<"\\N[0]">>
    %1 = comb.add %cl, %p1 : i32
    hw.output %0, %1 : i4, i32
  }

  // Collisions, structs, declarations, instances, interfaces, labels, loops.
  // CHECK-LABEL: module \top[0]
  // CHECK-NEXT:    #(parameter [3:0] \W[0] = 4) (
  // CHECK-NEXT:    input  [3:0]                                              \a[0] ,
  // CHECK-NEXT:                                                              \a[1] ,
  // CHECK-NEXT:                                                              \u[0] [0:1],
  // CHECK-NEXT:    input  [7:0]                                              \x[0] ,
  // CHECK-NEXT:    input  [8:0]                                              \y[0] ,
  // CHECK-NEXT:    input  struct packed {logic \f[0] ; logic [3:0] \f[1] ; } \s[0] ,
  // CHECK-NEXT:    input  \pkg[0] ::\t[0]                                    \pkg_in[0] ,
  // CHECK-NEXT:    input  \pkg[0] ::\t[0] [1:0]                              \pkg_arr[0] ,
  // CHECK-NEXT:    input                                                     wire_0,
  // CHECK-NEXT:                                                              \wire ,
  // CHECK-NEXT:                                                              a,
  // CHECK-NEXT:                                                              \a_0 ,
  // CHECK-NEXT:                                                              \dup[0] ,
  // CHECK-NEXT:                                                              \dup[0]_0 ,
  // CHECK-NEXT:                                                              _5Ca_b,
  // CHECK-NEXT:                                                              _5C,
  // CHECK-NEXT:    output [3:0]                                              \c[0] ,
  // CHECK-NEXT:    output                                                    \c[1] ,
  // CHECK-NEXT:    output \pkg[0] ::\t[0]                                    \c[2] ,
  // CHECK-NEXT:    output \pkg[0] ::\E[0]                                    \c[3] ,
  // CHECK-NEXT:    output struct packed {logic \f[0] ; logic [3:0] \f[1] ; } \c[4]
  // CHECK-NEXT:  );
  // CHECK:         wire       [3:0] \w[0] ;
  // CHECK-NEXT:    var logic  [3:0] \r[0] ;
  // CHECK-NEXT:    localparam [3:0] \lp[0] = \W[0] ;
  // CHECK-NEXT:    assign \w[0] =
  // CHECK-NEXT:      \a[0] + \a[1] ^ {\a[0] [2:1], \a[0] [2:1]} ^ {4{$signed(\a[0] ) < $signed(\a[1] )}}
  // CHECK-NEXT:      ^ \s[0] .\f[1] ;
  // CHECK-NEXT:    \sub[0] #(
  // CHECK-NEXT:      .\P[0] (\W[0] )
  // CHECK-NEXT:    ) \inst[0] (
  // CHECK-NEXT:      .\in[0]  (\w[0] ),
  // CHECK-NEXT:      .\in[1]  (\u[0] ),
  // CHECK-NEXT:      .\x[0]   (\x[0] ),
  // CHECK-NEXT:      .\y[0]   (\y[0] ),
  // CHECK-NEXT:      .\out[0] (_5Cinst5B05D_5Cout5B05D),
  // CHECK-NEXT:      .\out[1] (/* unused */)
  // CHECK-NEXT:    );
  // CHECK-NEXT:    \if[0] \ifi[0] ();
  // CHECK-NEXT:    assign \ifi[0] .\sig[0] = \a[0] ;
  // CHECK-NEXT:    wire             _GEN =
  // CHECK-NEXT:      wire_0 ^ \wire ^ a ^ \a_0 ^ \dup[0] ^ \dup[0]_0 ^ _5Ca_b ^ _5C ^ \s[0] .\f[0] ;
  // CHECK-NEXT:    initial begin
  // CHECK-NEXT:      \r[0] = \a[0] ;
  // CHECK-NEXT:      for (logic [3:0] \idx[0] = 4'h0; \idx[0] < 4'h4; \idx[0] += 4'h1) begin
  // CHECK-NEXT:        \r[0] = \r[0] ^ \idx[0] ;
  // CHECK-NEXT:      end
  // CHECK-NEXT:      \lbl[0] : assert(_GEN);
  // CHECK-NEXT:    end // initial
  // CHECK-NEXT:    assign \c[0] = _5Cinst5B05D_5Cout5B05D & \ifi[0] .\sig[0] ;
  // CHECK-NEXT:    assign \c[1] = _GEN;
  // CHECK-NEXT:    assign \c[2] = \pkg_in[0] ^ \pkg_arr[0] [1'h0];
  // CHECK-NEXT:    assign \c[3] = \pkg[0] ::\E[0]_e0 ;
  // CHECK-NEXT:    assign \c[4] = '{\f[0] : _GEN, \f[1] : \s[0] .\f[1] };
  // CHECK-NEXT:  endmodule
  hw.module @"\\top[0]"<"\\W[0]": i4 = 4>(
      in %a0 "\\a[0]" : i4,
      in %a1 "\\a[1]" : i4,
      in %uarr "\\u[0]" : !hw.uarray<2xi4>,
      in %x "\\x[0]" : i8,
      in %y "\\y[0]" : i9,
      in %s "\\s[0]" : !hw.struct<"\\f[0]": i1, "\\f[1]": i4>,
      in %pkgIn "\\pkg_in[0]" : !hw.typealias<@"\\pkg[0]"::@t, i8>,
      in %pkgArr "\\pkg_arr[0]" : !hw.array<2x!hw.typealias<@"\\pkg[0]"::@t, i8>>,
      in %wire_kw "wire" : i1,
      in %wire_esc "\\wire" : i1,
      in %plain_a "a" : i1,
      in %esc_a "\\a" : i1,
      in %dup0 "\\dup[0]" : i1,
      in %dup1 "\\dup[0]" : i1,
      in %bad_esc "\\a b" : i1,
      in %bad_bs "\\" : i1,
      out "\\c[0]" : i4,
      out "\\c[1]" : i1,
      out "\\c[2]" : !hw.typealias<@"\\pkg[0]"::@t, i8>,
      out "\\c[3]" : !hw.typealias<@"\\pkg[0]"::@E, !hw.enum<e0, e1>>,
      out "\\c[4]" : !hw.struct<"\\f[0]": i1, "\\f[1]": i4>
  ) {
    %w = sv.wire name "\\w[0]" : !sv.net<i4>
    %r = sv.var name "\\r[0]" : !sv.var<i4>
    %lp = sv.localparam {name = "\\lp[0]", value = #hw.param.decl.ref<"\\W[0]"> : i4} : i4
    %sum = comb.add %a0, %a1 : i4
    %cmp = comb.icmp slt %a0, %a1 : i4
    %ext = comb.extract %a0 from 1 : (i4) -> i2
    %cat = comb.concat %ext, %ext : i2, i2
    %rep = comb.replicate %cmp : (i1) -> i4
    %f0 = hw.struct_extract %s["\\f[0]"] : !hw.struct<"\\f[0]": i1, "\\f[1]": i4>
    %f1 = hw.struct_extract %s["\\f[1]"] : !hw.struct<"\\f[0]": i1, "\\f[1]": i4>
    %mix = comb.xor %sum, %cat, %rep, %f1 : i4
    sv.assign %w, %mix : !sv.net<i4>, i4
    %w_val = sv.read_inout %w : !sv.net<i4>

    %inst_out:2 = hw.instance "\\inst[0]" @"\\sub[0]"<"\\P[0]": i4 = #hw.param.decl.ref<"\\W[0]">, "\\N[0]": i32 = 8>(
        "\\in[0]": %w_val: i4,
        "\\in[1]": %uarr: !hw.uarray<2xi4>,
        "\\x[0]": %x: i8,
        "\\y[0]": %y: i9) -> ("\\out[0]": i4, "\\out[1]": i32)

    %ifi = sv.interface.instance name "\\ifi[0]" : !sv.interface<@"\\if[0]">
    sv.interface.signal.assign %ifi(@"\\if[0]"::@"\\sig[0]") = %a0 : i4
    %sig_val = sv.interface.signal.read %ifi(@"\\if[0]"::@"\\sig[0]") : i4
    %out0 = comb.and %inst_out#0, %sig_val : i4

    %flag0 = comb.xor %wire_kw, %wire_esc, %plain_a, %esc_a, %dup0, %dup1, %bad_esc, %bad_bs, %f0 : i1

    %c0 = hw.constant 0 : i1
    %pkgElem = hw.array_get %pkgArr[%c0] : !hw.array<2x!hw.typealias<@"\\pkg[0]"::@t, i8>>, i1
    %out2 = comb.xor %pkgIn, %pkgElem : !hw.typealias<@"\\pkg[0]"::@t, i8>

    %ev = hw.enum.constant e0 : !hw.typealias<@"\\pkg[0]"::@E, !hw.enum<e0, e1>>
    %s_inj = hw.struct_inject %s["\\f[0]"], %flag0 : !hw.struct<"\\f[0]": i1, "\\f[1]": i4>

    %c0_i4 = hw.constant 0 : i4
    %c4_i4 = hw.constant 4 : i4
    %c1_i4 = hw.constant 1 : i4
    sv.initial {
      sv.bpassign %r, %a0 : !sv.var<i4>, i4
      "sv.for"(%c0_i4, %c4_i4, %c1_i4) <{inductionVarName = "\\idx[0]"}> ({
      ^bb0(%i: i4):
        %cur = sv.read_inout %r : !sv.var<i4>
        %next = comb.xor %cur, %i : i4
        sv.bpassign %r, %next : !sv.var<i4>, i4
      }) : (i4, i4, i4) -> ()
      sv.assert %flag0, immediate label "\\lbl[0]"
    }

    hw.output %out0, %flag0, %out2, %ev, %s_inj : i4, i1, !hw.typealias<@"\\pkg[0]"::@t, i8>, !hw.typealias<@"\\pkg[0]"::@E, !hw.enum<e0, e1>>, !hw.struct<"\\f[0]": i1, "\\f[1]": i4>
  }

  // Escaped XMR, verbatim, and bind.
  hw.hierpath @hp [@"\\xmr_top"::@inst, @"\\xmr_sub"::@sig]

  // CHECK-LABEL: module \xmr_sub (
  // CHECK-NEXT:    input \in[0]
  // CHECK-NEXT:  );
  // CHECK:         wire \sig[0] = \in[0] ;
  // CHECK-NEXT:  endmodule
  hw.module @"\\xmr_sub"(in %in "\\in[0]" : i1) {
    %w = sv.wire sym @sig name "\\sig[0]" : !sv.net<i1>
    sv.assign %w, %in : !sv.net<i1>, i1
  }

  // CHECK-LABEL: module \xmr_top (
  // CHECK-NEXT:    input  \a[0] ,
  // CHECK-NEXT:    output \b[0] ,
  // CHECK-NEXT:           \c[0]
  // CHECK-NEXT:  );
  // CHECK:         \xmr_sub \inst[0] (
  // CHECK-NEXT:      .\in[0] (\a[0] )
  // CHECK-NEXT:    );
  // CHECK-NEXT:    // verb \a[0] , \xmr_sub ;
  // CHECK-NEXT:    assign \b[0] = \xmr_top .\inst[0] .\sig[0] ;
  // CHECK-NEXT:    assign \c[0] = \p[0] .\q[0] .\r[0] ;
  // CHECK-NEXT:  endmodule
  hw.module @"\\xmr_top"(in %a "\\a[0]" : i1, out "\\b[0]" : i1, out "\\c[0]" : i1) {
    hw.instance "\\inst[0]" sym @inst @"\\xmr_sub"("\\in[0]": %a: i1) -> ()
    hw.instance "\\bound[0]" sym @bound @"\\xmr_sub"("\\in[0]": %a: i1) -> () {doNotPrint}
    %ref = sv.xmr.ref @hp : !sv.net<i1>
    %v1 = sv.read_inout %ref : !sv.net<i1>
    %xmr = sv.xmr "\\p[0]", "\\q[0]", "\\r[0]" : !sv.net<i1>
    %v2 = sv.read_inout %xmr : !sv.net<i1>
    sv.verbatim "// verb {{0}}, {{1}};" (%a) : i1 {symbols = [@"\\xmr_sub"]}
    hw.output %v1, %v2 : i1, i1
  }

  // CHECK: bind \xmr_top \xmr_sub \bound[0] (
  // CHECK-NEXT:   .\in[0] (\a[0] )
  // CHECK-NEXT: );
  sv.bind #hw.innerNameRef<@"\\xmr_top"::@bound>
}
