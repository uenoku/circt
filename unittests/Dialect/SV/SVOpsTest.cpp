//===- SVOpsTest.cpp - SV op unit tests -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/SV/SVOps.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/SV/SVDialect.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace circt;
using namespace hw;
using namespace sv;

namespace {

TEST(SVVerbatimModuleOpTest, GetPortListArgNumIsDirectionRelative) {
  MLIRContext context;
  context.loadDialect<SVDialect, HWDialect>();
  LocationAttr loc = UnknownLoc::get(&context);
  auto module = ModuleOp::create(loc);
  auto builder = ImplicitLocOpBuilder::atBlockEnd(loc, module.getBody());

  auto i1 = builder.getIntegerType(1);
  SmallVector<PortInfo> ports;
  ports.push_back(
      {{builder.getStringAttr("in0"), i1, ModulePort::Direction::Input}});
  ports.push_back(
      {{builder.getStringAttr("out0"), i1, ModulePort::Direction::Output}});
  ports.push_back(
      {{builder.getStringAttr("in1"), i1, ModulePort::Direction::Input}});
  ports.push_back(
      {{builder.getStringAttr("out1"), i1, ModulePort::Direction::Output}});
  ports.push_back(
      {{builder.getStringAttr("out2"), i1, ModulePort::Direction::Output}});

  auto verbatimModule = SVVerbatimModuleOp::create(
      builder, builder.getStringAttr("Top"), ports,
      FlatSymbolRefAttr::get(builder.getStringAttr("source")));

  auto portList = verbatimModule.getPortList();
  ASSERT_EQ(portList.size(), 5u);

  EXPECT_EQ(portList[0].name, builder.getStringAttr("in0"));
  EXPECT_EQ(portList[0].argNum, 0u);

  EXPECT_EQ(portList[1].name, builder.getStringAttr("out0"));
  EXPECT_EQ(portList[1].argNum, 0u);

  EXPECT_EQ(portList[2].name, builder.getStringAttr("in1"));
  EXPECT_EQ(portList[2].argNum, 1u);

  EXPECT_EQ(portList[3].name, builder.getStringAttr("out1"));
  EXPECT_EQ(portList[3].argNum, 1u);

  EXPECT_EQ(portList[4].name, builder.getStringAttr("out2"));
  EXPECT_EQ(portList[4].argNum, 2u);
}

TEST(SVDialectNameTest, EscapedNames) {
  EXPECT_TRUE(sv::isEscapedName("\\a[0]"));
  EXPECT_TRUE(sv::isEscapedName("\\$add"));
  EXPECT_TRUE(sv::isEscapedName("\\wire"));
  EXPECT_TRUE(sv::isEscapedName("\\a\\b"));
  EXPECT_FALSE(sv::isEscapedName(""));
  EXPECT_FALSE(sv::isEscapedName("\\"));
  EXPECT_FALSE(sv::isEscapedName("a[0]"));
  EXPECT_FALSE(sv::isEscapedName("\\a b"));
  EXPECT_FALSE(sv::isEscapedName("\\a\tb"));
  EXPECT_FALSE(sv::isEscapedName("\\a\nb"));

  EXPECT_TRUE(sv::isNameValid("\\a[0]", false));
  EXPECT_TRUE(sv::isNameValid("\\wire", false));
  EXPECT_TRUE(sv::isNameValid("\\WIRE", true));
  EXPECT_FALSE(sv::isNameValid("wire", false));
  EXPECT_FALSE(sv::isNameValid("WIRE", true));
  EXPECT_FALSE(sv::isNameValid("\\a b", false));

  llvm::StringMap<size_t> used;
  // Valid escaped names are preserved and uniquified on collision.
  EXPECT_EQ(sv::legalizeName("\\a[0]", used, false), "\\a[0]");
  EXPECT_EQ(sv::legalizeName("\\a[0]", used, false), "\\a[0]_0");

  // Simple and escaped versions of the same identifier collide per IEEE 1800.
  EXPECT_EQ(sv::legalizeName("foo", used, false), "foo");
  EXPECT_EQ(sv::legalizeName("\\foo", used, false), "\\foo_0");
  EXPECT_EQ(sv::legalizeName("\\bar", used, false), "\\bar");
  EXPECT_EQ(sv::legalizeName("bar", used, false), "bar_0");

  // Reserved keyword renamed to wire_0 does not falsely collide with `\wire`.
  EXPECT_EQ(sv::legalizeName("wire", used, false), "wire_0");
  EXPECT_EQ(sv::legalizeName("\\wire", used, false), "\\wire");
  // Duplicate `\wire` must avoid `wire_0` (already emitted) -> `\wire_1`.
  EXPECT_EQ(sv::legalizeName("\\wire", used, false), "\\wire_1");

  // Invalid escaped names are still mangled.
  EXPECT_EQ(sv::legalizeName("\\", used, false), "_5C");
  EXPECT_EQ(sv::legalizeName("\\a b", used, false), "_5Ca_b");
}

} // namespace
