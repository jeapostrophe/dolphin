// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// JitArm64's AOT form for a module: a code file of the disc (an .rso, a .rel) the game loads at an
// address its heap decides, relocating it there (retro-trainer PLAN RT-132; cores/AOT-DESIGN.md,
// "Modules"). Its blocks are compiled once, relative to the module's base, and run wherever it is
// loaded.
//
// The code. Every guest address the compiler writes for a block of a module goes through
// GuestAddress2R: one inside the module is its base, read from PowerPCState::aot_module_base, plus
// its offset; one outside (a call into the executable) is a constant, since the executable does not
// move. The 16-bit halves of addresses the loader writes into the module's words are such
// addresses too: constant propagation takes them for unknown (JitArm64::DoJit) and the op computes
// its own from the base (AotLoadHalf). An op whose operand moves and whose handler does not call it
// is AotUnhandled, and the emit writes no image. Nothing else of a block depends on the base; the
// check of that is the emit's: each block is compiled for two bases and must give the same machine
// code, facts and links. A block's boundaries and cycle counts are the analyzer's and the op
// table's, as for any block.
//
// The records. A module's block is keyed by its entry's offset, with its module in the feature
// flags (ModuleFlags); its links the same way, so a slot means one offset of one module wherever it
// is. The word looked for in memory is Module::WordAt's, relocated for the base.
//
// At run time. A block missing at an address is looked for by the address (the executable's, the
// vectors'), then in the modules placed there, then in a module found by content: an anchor, a run
// of ANCHOR_WORDS words no relocation touches that occurs once in the game's code, read around the
// address straight from RAM (never through the emulated instruction cache, which a savestate
// holds). A block is installed only where its own words, relocated for that base, are the
// memory's. One base is live a module and the newest wins: a block matching at another base drops
// the blocks installed at the old one. A module that keeps flipping between two copies has the
// second interpreted, correctly, until the next state load; one reloaded elsewhere, its old copy
// gone, moves as often as it likes. A state load (ClearCache) forgets every base.

#include "Core/PowerPC/JitArm64/JitArm64_Aot.h"

#include <algorithm>
#include <cstring>
#include <span>

#include "Common/Swap.h"
#include "Core/HW/Memmap.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/JitArm64/JitArm64_RegCache.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"

using namespace Arm64Gen;

namespace JitArm64Aot
{
static_assert(sizeof(ModuleReloc) == 16);

// A module's offsets, and its relocations' targets, are below this: two immediate ADDs reach them
constexpr u32 MODULE_SIZE_MAX = 1 << 24;
// How often a module may leave a base where it still is, between two state loads
constexpr u32 MODULE_MOVES_MAX = 16;
// How far around an address its module's anchors are looked for, in words
constexpr u32 ANCHOR_REACH = 4096;

u64 AnchorHash(const u32* words)
{
  return Fnv64(words, 4 * ANCHOR_WORDS);
}

const ModuleReloc* Module::RelocAt(u32 offset) const
{
  const ModuleReloc* const end = relocs + nrelocs;
  const ModuleReloc* const r = std::lower_bound(
      relocs, end, offset, [](const ModuleReloc& reloc, u32 at) { return reloc.at < at; });
  return r != end && r->at == offset ? r : nullptr;
}

u32 Module::WordAt(u32 offset, u32 at_base) const
{
  const u32 word = words[(offset - text) / 4];
  const ModuleReloc* const r = RelocAt(offset);
  if (!r)
    return word;
  const u32 target = r->absolute ? r->value : at_base + r->value;
  const u32 here = at_base + offset;
  switch (r->type)
  {
  case R_PPC_ADDR32:
    return target;
  case R_PPC_ADDR16_LO:
    return (word & 0xffff0000) | (target & 0xffff);
  case R_PPC_ADDR16_HI:
    return (word & 0xffff0000) | target >> 16;
  case R_PPC_ADDR16_HA:
    return (word & 0xffff0000) | (target + 0x8000) >> 16;
  case R_PPC_REL24:
    return (word & 0xfc000003) | ((target - here) & 0x03fffffc);
  case R_PPC_REL14:
    return (word & 0xffff0003) | ((target - here) & 0xfffc);
  }
  return word;  // CheckModule refuses any other type
}

bool Module::BranchesReach(u32 at_base) const
{
  return std::ranges::all_of(std::span(relocs, nrelocs), [&](const ModuleReloc& r) {
    const u32 bits = r.type == R_PPC_REL24 ? 26 : r.type == R_PPC_REL14 ? 16 : 32;
    const s64 distance =
        static_cast<s32>((r.absolute ? r.value : at_base + r.value) - at_base - r.at);
    return distance >= -(1LL << (bits - 1)) && distance < 1LL << (bits - 1);
  });
}

bool CheckModule(const Module& m)
{
  const auto fits = [](u64 offset) { return offset % 4 == 0 && offset < MODULE_SIZE_MAX; };
  if (!fits(m.text) || !fits(m.text + 4ULL * m.nwords))
    return false;
  u32 next = m.text;
  for (const ModuleReloc& r : std::span(m.relocs, m.nrelocs))
  {
    const bool known = r.type == R_PPC_ADDR32 || r.type == R_PPC_ADDR16_LO ||
                       r.type == R_PPC_ADDR16_HI || r.type == R_PPC_ADDR16_HA ||
                       r.type == R_PPC_REL24 || r.type == R_PPC_REL14;
    if (!known || r.at < next || !m.Holds(r.at) || r.at % 4 != 0 ||
        (!r.absolute && r.value >= MODULE_SIZE_MAX - 0x8000))
      return false;
    next = r.at + 4;
  }
  return true;
}
}  // namespace JitArm64Aot

using namespace JitArm64Aot;

// The compiler's part.

std::optional<u32> JitArm64::AotUnitOffset(u32 address) const
{
  if (!m_aot || m_aot->unit_module < 0)
    return std::nullopt;
  const Module& m = m_aot->modules[m_aot->unit_module];
  const u32 offset = address - m_aot->unit_base;
  // the end of the text too: where a block that stops there would go on
  if (offset < m.text || offset > m.text + 4 * m.nwords)
    return std::nullopt;
  return offset;
}

void JitArm64::AotModuleAddress(ARM64XEmitter& e, ARM64Reg rd, u32 module, u32 offset)
{
  static_assert(PPCSTATE_OFF(aot_module_base) + 4 * PowerPC::PowerPCState::AOT_MODULES <= 16380,
                "a module's base must be within an LDR's reach of PPC_REG");
  // Always three instructions, which neither touch the flags nor need another register
  e.LDR(IndexType::Unsigned, rd, PPC_REG, PPCSTATE_OFF(aot_module_base) + 4 * module);
  e.ADD(rd, rd, offset >> 12, true);
  e.ADD(rd, rd, offset & 0xfff);
}

void JitArm64::GuestAddress2R(ARM64Reg rd, u32 address, bool leaves)
{
  if (leaves)
    AotLeaves(address);
  if (const std::optional<u32> offset = AotUnitOffset(address))
    AotModuleAddress(*this, rd, static_cast<u32>(m_aot->unit_module), *offset);
  else
    MOVI2R(rd, address);
}

void JitArm64::AotLeaves(u32 address)
{
  if (m_aot && m_aot->from_disc)
    m_aot->leaves.push_back(address);
}

bool JitArm64::AotHasRelocatedHalf(u32 address) const
{
  const std::optional<u32> offset = AotUnitOffset(address);
  if (!offset)
    return false;
  const ModuleReloc* const r = m_aot->modules[m_aot->unit_module].RelocAt(*offset);
  // a branch's displacement is no operand: its target is js.op->branchTo, a guest address
  return r && !r->absolute && r->type != R_PPC_REL24 && r->type != R_PPC_REL14;
}

bool JitArm64::AotLoadHalf(ARM64Reg rd, bool shifted)
{
  if (!AotHasRelocatedHalf(js.compilerPC))
    return false;
  const u32 module = static_cast<u32>(m_aot->unit_module);
  const ModuleReloc& r = *m_aot->modules[module].RelocAt(js.compilerPC - m_aot->unit_base);
  const bool low = r.type == R_PPC_ADDR16_LO;
  if (!low && r.type != R_PPC_ADDR16_HI && r.type != R_PPC_ADDR16_HA)
    return false;
  AotModuleAddress(*this, rd, module, r.value + (r.type == R_PPC_ADDR16_HA ? 0x8000 : 0));
  if (low && shifted)
    LSL(rd, rd, 16);
  else if (low)
    SXTH(rd, rd);
  else if (shifted)
    AND(rd, rd, LogicalImm(0xffff0000, GPRSize::B32));
  else
    ASR(rd, rd, 16);
  m_aot->half_loaded = true;
  return true;
}

void JitArm64::AotUnhandled(u32 address, const char* what)
{
  if (m_aot->unhandled_in_unit++ == 0)
  {
    fprintf(stderr, "JitArm64 AOT: module %d, offset %x: no base-relative code for %s\n",
            m_aot->unit_module, address - m_aot->unit_base, what);
  }
}

u64 JitArm64::AotLinkKey(u32 destination) const
{
  const u32 ff = m_ppc_state.feature_flags;
  if (const std::optional<u32> offset = AotUnitOffset(destination))
    return AotKey(*offset, ModuleFlags(static_cast<u32>(m_aot->unit_module), ff));
  return AotKey(destination, ff);
}

// Run time.

u64 JitArm64::AotBlockKey(const JitBlock& block) const
{
  if (block.aot_module < 0)
    return AotKey(block.effectiveAddress, block.feature_flags);
  const u32 module = static_cast<u32>(block.aot_module);
  return AotKey(block.effectiveAddress - m_aot->modules[module].base,
                ModuleFlags(module, block.feature_flags));
}

std::span<const u8> JitArm64::AotLiveRam(u32 em_address, u32* at)
{
  const auto translated = m_mmu.JitCache_TranslateAddress(em_address);
  if (!translated.valid)
    return {};
  auto& memory = m_system.GetMemory();
  std::span<const u8> ram(memory.GetRAM(), memory.GetRamSizeReal());
  *at = translated.address;
  if (*at >= 0x10000000 && memory.GetEXRAM())
  {
    ram = {memory.GetEXRAM(), memory.GetExRamSizeReal()};
    *at -= 0x10000000;
  }
  return *at < ram.size() ? ram : std::span<const u8>{};
}

bool JitArm64::AotModuleIsAt(const Module& m, u32 base)
{
  u32 at = 0;
  const std::span<const u8> ram = AotLiveRam(base + m.text, &at);
  if (ram.size() < at + 4ULL * m.nwords)
    return false;
  for (u32 i = 0; i < m.nwords; i++)
    if (Common::swap32(ram.data() + at + 4 * i) != m.WordAt(m.text + 4 * i, base))
      return false;
  return true;
}

bool JitArm64::AotPlaceModule(u32 module, u32 base)
{
  Module& m = m_aot->modules[module];
  if (m.placed && m.base == base)
    return true;
  if (m.placed)
  {
    // Two copies used by turns would move it without end; one that is gone cannot be gone back to
    if (AotModuleIsAt(m, m.base) && m.moves++ == MODULE_MOVES_MAX)
    {
      m.moves = MODULE_MOVES_MAX;
      return false;
    }
    m_aot->stats.module_moves++;
    // before the base changes: a block's link slot is found from the base it was installed at
    blocks.EraseAotModule(static_cast<s32>(module));
  }
  m.placed = true;
  m.base = base;
  m_ppc_state.aot_module_base[module] = base;
  fprintf(stderr, "JitArm64 AOT: module %u at %08x\n", module, base);
  return true;
}

void JitArm64::AotForgetModules()
{
  for (Module& m : m_aot->modules)
  {
    m.placed = false;
    m.moves = 0;
  }
}

bool JitArm64::AotFindModule(u32 em_address)
{
  if (m_aot->modules.empty())
    return false;
  const u32 ff = m_ppc_state.feature_flags;
  std::vector<std::pair<u32, u32>> tried;
  const auto try_module = [&](u32 module, u32 base) {
    const u32 offset = em_address - base;
    if (!m_aot->modules[module].Holds(offset) ||
        std::ranges::find(tried, std::pair(module, base)) != tried.end())
      return false;
    tried.emplace_back(module, base);
    return AotTryInstall(em_address, AotKey(offset, ModuleFlags(module, ff)),
                         static_cast<s32>(module), base);
  };
  for (u32 i = 0; i < m_aot->modules.size(); i++)
    if (m_aot->modules[i].placed && try_module(i, m_aot->modules[i].base))
      return true;

  u32 at = 0;
  const std::span<const u8> ram = AotLiveRam(em_address, &at);
  if (ram.empty())
    return false;
  const u32 first = at / 4 - std::min(at / 4, ANCHOR_REACH);
  const u32 last = static_cast<u32>(std::min<size_t>(at / 4 + ANCHOR_REACH, ram.size() / 4));
  std::vector<u32> live(last - first);
  for (u32 i = 0; i < live.size(); i++)
    live[i] = Common::swap32(ram.data() + 4 * (first + i));
  const auto try_anchor = [&](u32 i) {
    if (i + ANCHOR_WORDS > live.size())
      return false;
    const auto it = m_aot->anchors.find(AnchorHash(&live[i]));
    if (it == m_aot->anchors.end())
      return false;
    const ModuleAnchor& anchor = it->second;
    return try_module(anchor.module, em_address + 4 * (first + i) - at - anchor.offset);
  };
  // the nearest first
  const u32 middle = at / 4 - first;
  for (u32 i = middle; i < live.size(); i++)
    if (try_anchor(i))
      return true;
  for (u32 i = middle; i-- > 0;)
    if (try_anchor(i))
      return true;
  return false;
}
