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

TEST(SVDialectNameTest, NameValidity) {
  for (StringRef name : {"\\a[0]", "\\$add", "\\a\\b"})
    EXPECT_TRUE(sv::isEscapedName(name)) << name;
  for (StringRef name :
       {"", "\\", "a[0]", "\\a b", "\\a\tb", "\\a\nb", "\\a\x7f", "\\a\x80"})
    EXPECT_FALSE(sv::isEscapedName(name)) << name;

  EXPECT_TRUE(sv::isNameValid("\\a[0]", false));
  EXPECT_TRUE(sv::isNameValid("\\wire", false));
  EXPECT_TRUE(sv::isNameValid("\\WIRE", true));
  EXPECT_FALSE(sv::isNameValid("wire", false));
  EXPECT_FALSE(sv::isNameValid("WIRE", true));
  EXPECT_FALSE(sv::isNameValid("\\a b", false));
}

TEST(SVDialectNameTest, NameLegalization) {
  llvm::StringMap<size_t> used;
  EXPECT_EQ(sv::legalizeName("\\a[0]", used, false), "\\a[0]");
  EXPECT_EQ(sv::legalizeName("\\a[0]", used, false), "\\a[0]_0");
  EXPECT_EQ(sv::legalizeName("\\", used, false), "_5C");
  EXPECT_EQ(sv::legalizeName("\\a b", used, false), "_5Ca_b");

  StringRef simple = sv::legalizeName("foo", used, false);
  EXPECT_EQ(simple, "foo");
  EXPECT_TRUE(used.contains("\\foo"));
  EXPECT_EQ(sv::legalizeName("\\foo", used, false), "\\foo_0");
  EXPECT_EQ(sv::legalizeName("foo", used, false), "foo_1");
  EXPECT_EQ(simple, "foo");

  EXPECT_EQ(sv::legalizeName("\\bar_0", used, false), "\\bar_0");
  EXPECT_EQ(sv::legalizeName("\\bar", used, false), "\\bar");
  EXPECT_EQ(sv::legalizeName("bar", used, false), "bar_1");
}

TEST(SVDialectNameTest, NameReservations) {
  llvm::StringMap<size_t> used;
  sv::reserveName("foo", used, false);
  sv::reserveName("\\foo", used, false);
  EXPECT_EQ(used.size(), 1u);
  EXPECT_EQ(sv::legalizeName("foo", used, false), "foo_0");
  sv::reserveName("foo", used, false);
  sv::reserveName("\\foo_1", used, false);
  EXPECT_EQ(sv::legalizeName("\\foo", used, false), "\\foo_2");

  sv::reserveName("WIRE", used, true);
  EXPECT_EQ(sv::legalizeName("\\WIRE", used, true), "\\WIRE");
  EXPECT_EQ(sv::legalizeName("WIRE", used, true), "WIRE_0");
  sv::reserveName("WIRE", used, true);
  sv::reserveName("\\WIRE", used, true);
  EXPECT_EQ(sv::legalizeName("\\WIRE", used, true), "\\WIRE_1");
}

} // namespace
