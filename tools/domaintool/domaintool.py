#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "circt",
# ]
# ///
# ===----------------------------------------------------------------------===//
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# ===----------------------------------------------------------------------===//
"""Python prototype of domaintool using CIRCT's OM Evaluator bindings."""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Iterable, Sequence
from typing import Any

import circt
from circt.dialects import om
from circt.ir import Context, Module, SymbolTable, Type


@dataclasses.dataclass(eq=False)
class ClockDomain:
  """ClockDomain specification using object identity (`eq=False`)."""

  name: str
  source: ClockDomain | None = None
  relationship: str = "synchronous"


def _evaluate(
    module: Module,
    module_name: str,
    domains: Sequence[ClockDomain],
) -> om.Object:
  evaluator = om.Evaluator(module)
  bp = om.BasePath.get_empty(module.context)
  opt_any = om.OptionType.get(Type.parse("!om.any"))
  clk_ty = Type.parse("!om.class.type<@ClockDomain>")

  built: dict[ClockDomain, om.Object] = {}

  def instantiate_domain(d: ClockDomain) -> om.Object:
    if d not in built:
      src = (om.Option.some(instantiate_domain(d.source), opt_any)
             if d.source is not None else om.Option.empty(opt_any))
      built[d] = evaluator.instantiate("ClockDomain", bp, d.name, src,
                                       d.relationship)
    return built[d]

  class_name = f"{module_name}_Class"
  target_cls = SymbolTable(module.operation)[class_name]
  formals = [arg.type for arg in target_cls.regions[0].blocks[0].arguments[1:]]
  clk_params = sum(1 for ty in formals if ty == clk_ty)
  if len(domains) != clk_params:
    raise RuntimeError(
        f"class '{class_name}' expects {clk_params} ClockDomain(s), got {len(domains)}"
    )

  domain_iter = iter(instantiate_domain(d) for d in domains)
  actuals = [
      next(domain_iter) if ty == clk_ty else om.Unknown(ty) for ty in formals
  ]
  return evaluator.instantiate(class_name, bp, *actuals)


def _build_clock_spec(
    target_obj: om.Object,
    *,
    async_domains: Iterable[str] = (),
    static_domains: Iterable[str] = (),
) -> dict[str, Any]:
  async_set, static_set = set(async_domains), set(static_domains)

  # Group associations by ClockDomain object identity (preserving order).
  clock_assocs: dict[om.Object, list[Any]] = {}
  for field_name in target_obj.field_names:
    val = getattr(target_obj, field_name)
    if not isinstance(val, om.Object):
      continue
    if not {"domainInfo_out", "associations_out"}.issubset(val.field_names):
      continue
    info, assocs = val.domainInfo_out, val.associations_out
    if (isinstance(info, om.Unknown) and isinstance(info.type, om.ClassType) and
        info.type.name == "ClockDomain"):
      raise RuntimeError("domain of class 'ClockDomain' is unknown")
    if (isinstance(info, om.Object) and info.type.name == "ClockDomain" and
        isinstance(assocs, om.List)):
      clock_assocs.setdefault(info, []).extend(assocs)

  # Enforce unique names by object identity + union-find for sync relationships.
  by_name: dict[str, om.Object] = {}
  parent: dict[str, str] = {}

  def record_name(obj: om.Object, name: str) -> None:
    if name in by_name and by_name[name] != obj:
      raise RuntimeError(
          f"multiple ClockDomains are named '{name}', but Clock Spec JSON "
          "requires unique names")
    by_name[name] = obj

  def find(x: str) -> str:
    parent.setdefault(x, x)
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  clocks: list[str] = []
  async_ports: list[str] = []
  static_ports: list[str] = []
  sync_ports: dict[str, list[str]] = {}

  for obj, assocs in clock_assocs.items():
    name, source_opt, rel = obj.name_out, obj.source_out, obj.relationship_out
    if not isinstance(name, str) or not isinstance(rel, str):
      raise RuntimeError("ClockDomain has unknown name_out or relationship_out")
    if isinstance(source_opt, om.Unknown):
      raise RuntimeError("ClockDomain has unknown source_out")

    record_name(obj, name)
    find(name)
    if isinstance(source_opt, om.Option) and source_opt.has_value:
      src = source_opt.value
      if not isinstance(src, om.Object) or src.type.name != "ClockDomain":
        raise RuntimeError("source_out must reference a known ClockDomain")
      if not isinstance(src.name_out, str):
        raise RuntimeError("source ClockDomain has unknown name_out")
      record_name(src, src.name_out)
      rl, rm = find(src.name_out), find(name)
      if rl != rm:
        parent[rm] = rl

    ports = []
    for a in assocs:
      if not isinstance(a, om.Path) or a.ref is None:
        raise RuntimeError(f"invalid or deleted association path: {a!r}")
      ports.append(a.ref)

    if name in async_set:
      async_ports.extend(ports)
    elif name in static_set:
      static_ports.extend(ports)
    else:
      clocks.append(name)
      for p in ports:
        sync_ports.setdefault(name, []).append(p)

  return {
      "clocks": [{
          "name_pattern":
              name,
          "define_period":
              f"{name.upper()}_PERIOD",
          "clock_relationships": ([{
              "name_pattern": find(name),
              "relationship": "sync",
          }] if find(name) != name else []),
      } for name in clocks],
      "static_ports":
          static_ports,
      "asynchronous_ports":
          async_ports,
      "synchronous_ports": [{
          "name_pattern": name,
          "port_patterns": ports,
          "comment": None,
      } for name, ports in sync_ports.items()],
  }


def run_domaintool(
    mlir_source: str,
    *,
    module_name: str,
    domains: Sequence[ClockDomain],
    async_domains: Iterable[str] = (),
    static_domains: Iterable[str] = (),
) -> dict[str, Any]:
  with Context() as ctx:
    circt.register_dialects(ctx)
    mod = Module.parse(mlir_source, ctx)
    target = _evaluate(mod, module_name, domains)
    return _build_clock_spec(
        target,
        async_domains=async_domains,
        static_domains=static_domains,
    )


if __name__ == "__main__":
  mlir_text = (open(sys.argv[1], encoding="utf-8").read()
               if len(sys.argv) > 1 else sys.stdin.read())
  clk_a = ClockDomain(name="A", source=None, relationship="synchronous")
  clk_b = ClockDomain(name="B", source=clk_a, relationship="synchronous")
  print(
      json.dumps(
          run_domaintool(mlir_text, module_name="Foo", domains=[clk_a, clk_b]),
          indent=2,
      ))
