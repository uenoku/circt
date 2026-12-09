//===- Translation.cpp - CIRCT translation registration -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Support/Translation.h"
#include "circt/Support/Version.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/SourceMgr.h"

using namespace mlir;

namespace {
struct TranslationOptions {
  llvm::cl::opt<bool> emitBytecode{
      "emit-bytecode",
      llvm::cl::desc("Emit bytecode when generating MLIR output"),
      llvm::cl::init(false)};
  llvm::cl::opt<bool> force{"f",
                            llvm::cl::desc("Enable binary output on terminals"),
                            llvm::cl::init(false)};
};
} // namespace

static llvm::ManagedStatic<TranslationOptions> clOptions;

void circt::registerTranslationCLOptions() { *clOptions; }

/// Avoid writing binary data to a terminal unless explicitly requested.
static bool checkBytecodeOutputToConsole(llvm::raw_ostream &os) {
  if (os.is_displayed()) {
    llvm::errs() << "WARNING: You're attempting to print out a bytecode file.\n"
                    "This is inadvisable as it may cause display problems. If\n"
                    "you REALLY want to taste MLIR bytecode first-hand, you\n"
                    "can force output with the `-f' option.\n\n";
    return true;
  }
  return false;
}

circt::TranslateToMLIRRegistration::TranslateToMLIRRegistration(
    llvm::StringRef name, llvm::StringRef description,
    const TranslateRawSourceMgrToMLIRFunction &function,
    const DialectRegistrationFunction &dialectRegistration) {
  TranslateRegistration registration(
      name, description,
      [function, dialectRegistration](
          const std::shared_ptr<llvm::SourceMgr> &sourceMgr,
          llvm::raw_ostream &output, MLIRContext *context) -> LogicalResult {
        DialectRegistry registry;
        dialectRegistration(registry);
        context->appendDialectRegistry(registry);
        OwningOpRef<Operation *> op = function(*sourceMgr, context);
        if (!op || failed(verify(*op)))
          return failure();
        if (clOptions.isConstructed() && clOptions->emitBytecode &&
            (clOptions->force || !checkBytecodeOutputToConsole(output)))
          return writeBytecodeToFile(
              op.get(), output, BytecodeWriterConfig(circt::getCirctVersion()));
        op.get()->print(output);
        return success();
      });
}
