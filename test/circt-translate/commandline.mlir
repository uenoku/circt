// RUN: circt-translate --help | FileCheck %s

// CHECK: OVERVIEW: CIRCT Translation Testing Tool
// CHECK: --emit-bytecode{{.*}}Emit bytecode when generating MLIR output

// CHECK: Translations to perform
// CHECK: --export-calyx
// CHECK: --export-firrtl
// CHECK: --import-firrtl
