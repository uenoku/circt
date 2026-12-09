//===- Translation.h - Translation registration ------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_SUPPORT_TRANSLATION_H
#define CIRCT_SUPPORT_TRANSLATION_H

#include "mlir/Tools/mlir-translate/Translation.h"

namespace circt {

/// Register command-line options for CIRCT translations, including bytecode
/// output. These options are deliberately opt-in so that tools embedding the
/// translations can register their own output options.
void registerTranslationCLOptions();

/// Like mlir::TranslateToMLIRRegistration, but supports emitting MLIR bytecode
/// when requested through the CIRCT translation command-line options.
struct TranslateToMLIRRegistration {
  TranslateToMLIRRegistration(
      llvm::StringRef name, llvm::StringRef description,
      const mlir::TranslateRawSourceMgrToMLIRFunction &function,
      const mlir::DialectRegistrationFunction &dialectRegistration =
          [](mlir::DialectRegistry &) {});
};

} // namespace circt

#endif // CIRCT_SUPPORT_TRANSLATION_H
