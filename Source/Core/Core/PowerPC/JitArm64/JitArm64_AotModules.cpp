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
// The records. A module's block is an ImageBlock whose ea is its entry's offset, whose feature
// flags carry its module (ModuleFlags) and whose ops inside the module are named by offset, with
// the file's word; the word looked for in memory is Module::WordAt's, relocated for the base. Its
// links are keyed the same way, so a slot means one offset of one module wherever it is. After the
// last block the image's meta holds
//   the module count, then per module: text offset, word count, relocation count, the text's
//   words[], relocs[4 * n] (ModuleReloc);
//   the anchor count, then per anchor: hash (low, high), module, offset.
//
// At run time. A block missing at an address is looked for by the address (the executable's, the
// vectors'), then in the modules placed there, then in a module found by content: an anchor, a run
// of ANCHOR_WORDS words no relocation touches that occurs once in the game's code, read around the
// address straight from RAM (never through the emulated instruction cache, which a savestate
// holds). A block is installed only where its own words, relocated for that base, are the
// memory's. One base is live a module and the newest wins: a block matching at another base drops
// the blocks installed at the old one. A module that keeps flipping between two copies has the
// second interpreted, correctly, until the next state load; one reloaded elsewhere, its old copy
// gone, moves as often as it likes. A state load (ClearCache) forgets
// every base.
//
// The static list (DOLPHIN_AOT_STATIC, a file of little-endian words): what to compile, with no run
// behind it. The fixed groups' count, then per group: the feature flags, the segment count, per
// segment its address, word count and words, then the entry count and entries. Then the module
// count, and per module: text offset, word count, relocation count, the words as the file holds
// them, the relocations (ModuleReloc, by offset), then the entry count and entries, as offsets.
// A module's blocks may run into the first group's code, and are compiled under its flags.

#include "Core/PowerPC/JitArm64/JitArm64_Aot.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <span>

#include "Common/Swap.h"
#include "Core/HLE/HLE.h"
#include "Core/HW/Memmap.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/JitArm64/JitArm64_RegCache.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"

using namespace Arm64Gen;

namespace JitArm64Aot
{
// ELF's PowerPC relocation types (the RSO's and REL's too)
enum : u32
{
  R_PPC_ADDR32 = 1,
  R_PPC_ADDR16_LO = 4,
  R_PPC_ADDR16_HI = 5,
  R_PPC_ADDR16_HA = 6,
  R_PPC_REL24 = 10,
  R_PPC_REL14 = 11,
};
static_assert(sizeof(ModuleReloc) == 16);

// A module's offsets, and its relocations' targets, are below this: two immediate ADDs reach them
constexpr u32 MODULE_SIZE_MAX = 1 << 24;
// How often a module may leave a base where it still is, between two state loads
constexpr u32 MODULE_MOVES_MAX = 16;
// How far around an address its module's anchors are looked for, in words; the emit keeps one
// anchor in each ANCHOR_STRIDE words that have one
constexpr u32 ANCHOR_REACH = 4096;
constexpr u32 ANCHOR_STRIDE = 64;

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

// What the code above assumes of a module, whatever it was read from.
static bool CheckModule(const Module& m)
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

void JitArm64::GuestAddress2R(ARM64Reg rd, u32 address)
{
  if (const std::optional<u32> offset = AotUnitOffset(address))
    AotModuleAddress(*this, rd, static_cast<u32>(m_aot->unit_module), *offset);
  else
    MOVI2R(rd, address);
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

static u64 AnchorHash(const u32* words)
{
  return Fnv64(words, 4 * ANCHOR_WORDS);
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

// The modules' part of an image's meta, from the word after its last block; and what its blocks and
// links say of modules.
bool JitArm64::AotReadModules(const u32* w, const u32* end, std::string* why)
{
  m_aot->modules.clear();
  m_aot->anchors.clear();
  const auto have = [&](u64 n) { return static_cast<u64>(end - w) >= n; };
  const u32 count = have(1) ? *w++ : 0;
  if (count > PowerPC::PowerPCState::AOT_MODULES)
  {
    *why = fmt::format("{} of them", count);
    return false;
  }
  for (u32 i = 0; i < count; i++)
  {
    Module m;
    if (!have(3) || !have(3 + static_cast<u64>(w[1]) + 4ULL * w[2]))
    {
      *why = fmt::format("the meta ends inside module {}", i);
      return false;
    }
    m.text = w[0];
    m.nwords = w[1];
    m.nrelocs = w[2];
    m.words = w + 3;
    m.relocs = reinterpret_cast<const ModuleReloc*>(m.words + m.nwords);
    w = m.words + m.nwords + 4 * static_cast<size_t>(m.nrelocs);
    if (!CheckModule(m))
    {
      *why = fmt::format("module {} is malformed", i);
      return false;
    }
    m_aot->modules.push_back(m);
  }
  if (count)
  {
    if (!have(1) || !have(1 + 4ULL * w[0]))
    {
      *why = "the meta ends inside the anchors";
      return false;
    }
    for (u32 n = *w++; n; n--, w += 4)
    {
      if (w[2] >= count)
      {
        *why = fmt::format("an anchor names module {}", w[2]);
        return false;
      }
      m_aot->anchors.emplace(static_cast<u64>(w[1]) << 32 | w[0], ModuleAnchor{w[2], w[3]});
    }
    m_aot->link_stub_size = MODULE_LINK_STUB_SIZE;
  }
  const auto known = [count](u32 flags) { return ModuleOf(flags) < static_cast<s32>(count); };
  if (w != end || !std::ranges::all_of(m_aot->link_keys, [&](u64 k) { return known(k >> 32); }) ||
      !std::ranges::all_of(m_aot->image_blocks, [&](auto& b) { return known(b.first >> 32); }))
  {
    *why = "the meta does not end after them, or a block or link names one it lacks";
    return false;
  }
  return true;
}

// The emit from a static list.

namespace
{
struct CodeSegment
{
  u32 address;
  std::span<const u32> words;
};
struct Group
{
  u32 feature_flags;
  std::vector<CodeSegment> segments;
  std::span<const u32> entries;
};
struct StaticList
{
  std::vector<u32> file;
  std::vector<Group> groups;
  std::vector<Module> modules;
  std::vector<std::span<const u32>> module_entries;
};

bool ReadStaticList(const std::string& path, StaticList* out)
{
  std::ifstream f(path, std::ios::binary);
  const std::vector<char> raw{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
  if (raw.empty() || raw.size() % 4 != 0)
    return false;
  out->file.resize(raw.size() / 4);
  memcpy(out->file.data(), raw.data(), raw.size());
  std::span<const u32> left(out->file);
  bool ok = true;
  const auto take = [&](u64 n) {
    ok = ok && n <= left.size();
    const auto taken = left.first(ok ? static_cast<size_t>(n) : 0);
    left = left.subspan(taken.size());
    return taken;
  };
  const auto number = [&] {
    const auto one = take(1);
    return one.empty() ? 0u : one[0];
  };
  for (u32 groups = number(); ok && groups; groups--)
  {
    Group g{number(), {}, {}};
    for (u32 segments = number(); ok && segments; segments--)
    {
      const u32 address = number(), count = number();
      g.segments.push_back({address, take(count)});
    }
    g.entries = take(number());
    out->groups.push_back(std::move(g));
  }
  for (u32 modules = number(); ok && modules; modules--)
  {
    Module m;
    m.text = number();
    m.nwords = number();
    m.nrelocs = number();
    m.words = take(m.nwords).data();
    m.relocs = reinterpret_cast<const ModuleReloc*>(take(4ULL * m.nrelocs).data());
    ok = ok && CheckModule(m);
    out->modules.push_back(m);
    out->module_entries.push_back(take(number()));
  }
  return ok && left.empty() && !out->groups.empty() &&
         out->modules.size() <= PowerPC::PowerPCState::AOT_MODULES;
}

// Each module's anchors: the first run in each ANCHOR_STRIDE words that no relocation touches and
// that occurs once in the modules and `fixed` together. As the meta holds them.
std::vector<u32> MakeAnchors(const std::vector<Module>& modules,
                             const std::vector<CodeSegment>& fixed)
{
  std::unordered_map<u64, u32> times;
  const auto runs = [](size_t nwords) {
    return nwords < ANCHOR_WORDS ? 0 : nwords - ANCHOR_WORDS + 1;
  };
  for (const Module& m : modules)
    for (size_t i = 0; i < runs(m.nwords); i++)
      times[AnchorHash(m.words + i)]++;
  for (const CodeSegment& s : fixed)
    for (size_t i = 0; i < runs(s.words.size()); i++)
      times[AnchorHash(&s.words[i])]++;
  std::vector<u32> out{0};
  for (u32 n = 0; n < modules.size(); n++)
  {
    const Module& m = modules[n];
    size_t next = 0;
    for (size_t i = 0; i < runs(m.nwords); i++)
    {
      const u32 offset = m.text + 4 * static_cast<u32>(i);
      if (i < next)
        continue;
      const u64 hash = AnchorHash(m.words + i);
      bool plain = times[hash] == 1;
      for (u32 k = 0; k < ANCHOR_WORDS && plain; k++)
        plain = !m.RelocAt(offset + 4 * k);
      if (!plain)
        continue;
      out.insert(out.end(), {static_cast<u32>(hash), static_cast<u32>(hash >> 32), n, offset});
      out[0]++;
      next = (i / ANCHOR_STRIDE + 1) * ANCHOR_STRIDE;
    }
  }
  return out;
}
}  // namespace

// Compiles every entry of the list and writes the image, or, when a block did not compile, holds a
// host address or an operand with no base-relative code, or is not the same for two bases, none
// (exit 3).
void JitArm64::AotEmitStatic()
{
  const Settings& cfg = GetSettings();
  StaticList list;
  if (!ReadStaticList(cfg.static_list, &list))
  {
    fprintf(stderr, "JitArm64 AOT static: %s is no static list\n", cfg.static_list.c_str());
    std::exit(2);
  }
  const auto start = std::chrono::steady_clock::now();
  m_aot->modules = list.modules;
  if (!list.modules.empty())
    m_aot->link_stub_size = MODULE_LINK_STUB_SIZE;

  std::vector<u8> code(m_aot->routines_begin, m_aot->routines_begin + m_aot->routines_size);
  std::vector<u32> meta_blocks;
  u32 nblocks = 0, failed = 0, unresolved = 0, unhandled = 0, differs = 0;
  struct Compiled
  {
    std::vector<u8> code;
    std::vector<u32> ops, facts;
    bool operator==(const Compiled&) const = default;
  };
  // One block, its space freed; an op inside the module being compiled is named by its offset
  const auto compile = [&](u32 ea, Compiled* out) {
    m_aot_last_block = nullptr;
    Jit(ea, false);
    const JitBlock* const b = m_aot_last_block;
    if (!b)
    {
      fprintf(stderr, "JitArm64 AOT static: %08x did not compile\n", ea);
      failed++;
      return false;
    }
    unresolved += m_aot->imports.unresolved_in_unit != 0;
    unhandled += m_aot->unhandled_in_unit != 0;
    out->code.assign(b->normalEntry, b->near_end);
    out->facts = m_aot->facts;
    out->ops.clear();
    for (u32 i = 0; i < code_block.m_num_instructions; i++)
    {
      const u32 address = m_code_buffer[i].address;
      const Module* const m =
          m_aot->unit_module < 0 ? nullptr : &m_aot->modules[m_aot->unit_module];
      if (const u32 offset = address - m_aot->unit_base; m && m->Holds(offset))
        out->ops.insert(out->ops.end(), {offset, m->words[(offset - m->text) / 4]});
      else
        out->ops.insert(out->ops.end(), {address, m_code_buffer[i].inst.hex});
    }
    EraseSingleBlock(*b);
    return true;
  };
  const auto add = [&](u32 ea, u32 flags, const Compiled& c) {
    meta_blocks.insert(meta_blocks.end(),
                       {ea, flags, static_cast<u32>(c.ops.size() / 2), 0,
                        static_cast<u32>(c.facts.size() / 4), static_cast<u32>(code.size()),
                        static_cast<u32>(c.code.size())});
    meta_blocks.insert(meta_blocks.end(), c.ops.begin(), c.ops.end());
    meta_blocks.insert(meta_blocks.end(), c.facts.begin(), c.facts.end());
    code.insert(code.end(), c.code.begin(), c.code.end());
    nblocks++;
  };

  const u32 saved_ff = m_ppc_state.feature_flags;
  const std::unordered_map<u32, u32> no_hooks;
  HLE::SetAotHookOverride(&no_hooks);
  const auto words_of = [](const Group& g) {
    std::unordered_map<u32, u32> words;
    for (const CodeSegment& s : g.segments)
      for (size_t i = 0; i < s.words.size(); i++)
        words.emplace(s.address + 4 * static_cast<u32>(i), s.words[i]);
    return words;
  };
  Compiled block, other;
  for (const Group& g : list.groups)
  {
    const std::unordered_map<u32, u32> words = words_of(g);
    m_ppc_state.feature_flags = static_cast<CPUEmuFeatureFlags>(g.feature_flags);
    m_mmu.SetAotFetchOverride(&words);
    for (const u32 ea : g.entries)
      if (compile(ea, &block))
        add(ea, g.feature_flags, block);
  }

  // Two bases above the fixed code whose sums with an offset always differ in the high half and,
  // for most offsets, in the low half's sign
  const Group& fixed = list.groups[0];
  m_ppc_state.feature_flags = static_cast<CPUEmuFeatureFlags>(fixed.feature_flags);
  u32 top = 0;
  for (const CodeSegment& s : fixed.segments)
    top = std::max(top, s.address + 4 * static_cast<u32>(s.words.size()));
  const std::array<u32, 2> bases = {(top & 0xffff0000) + 0x001147a0,
                                    (top & 0xffff0000) + 0x0095bc60};
  std::array<std::unordered_map<u32, u32>, 2> words;
  words.fill(list.modules.empty() ? std::unordered_map<u32, u32>{} : words_of(fixed));
  for (u32 n = 0; n < list.modules.size(); n++)
  {
    const Module& m = m_aot->modules[n];
    // A wrapped branch would go to the same wrong target from both bases, which no comparison sees
    if (!m.BranchesReach(bases[0]) || !m.BranchesReach(bases[1]))
    {
      fprintf(stderr, "JitArm64 AOT static: module %u: a branch does not reach from %08x or %08x\n",
              n, bases[0], bases[1]);
      failed++;
      continue;
    }
    const u32 blocks_before = nblocks, differs_before = differs;
    const size_t code_before = code.size();
    for (u32 b = 0; b < 2; b++)
      for (u32 offset = m.text; m.Holds(offset); offset += 4)
        words[b][bases[b] + offset] = m.WordAt(offset, bases[b]);
    m_aot->unit_module = static_cast<s32>(n);
    for (const u32 offset : list.module_entries[n])
    {
      bool ok = true;
      for (u32 b = 0; b < 2; b++)
      {
        m_aot->unit_base = bases[b];
        m_mmu.SetAotFetchOverride(&words[b]);
        ok = ok && compile(bases[b] + offset, b ? &other : &block);
      }
      if (!ok)
        continue;
      if (!(block == other) && differs++ < 10)
      {
        const size_t shorter = std::min(block.code.size(), other.code.size());
        size_t at = 0;
        while (at + 4 <= shorter && !memcmp(&block.code[at], &other.code[at], 4))
          at += 4;
        fprintf(stderr,
                "JitArm64 AOT static: module %u, offset %x: not the same for two bases "
                "(%zu and %zu bytes, the first other instruction at +%zx)\n",
                n, offset, block.code.size(), other.code.size(), at);
      }
      add(offset, ModuleFlags(n, fixed.feature_flags), block);
    }
    m_aot->unit_module = -1;
    for (u32 b = 0; b < 2; b++)
      for (u32 offset = m.text; m.Holds(offset); offset += 4)
        words[b].erase(bases[b] + offset);
    fprintf(stderr,
            "JitArm64 AOT static: module %u: %u blocks, %zu bytes of code, %u not the same "
            "for two bases\n",
            n, nblocks - blocks_before, code.size() - code_before, differs - differs_before);
  }
  m_mmu.SetAotFetchOverride(nullptr);
  HLE::SetAotHookOverride(nullptr);
  m_ppc_state.feature_flags = static_cast<CPUEmuFeatureFlags>(saved_ff);

  std::vector<u32> meta_modules;
  if (!list.modules.empty())
  {
    meta_modules.push_back(static_cast<u32>(list.modules.size()));
    for (const Module& m : list.modules)
    {
      meta_modules.insert(meta_modules.end(), {m.text, m.nwords, m.nrelocs});
      meta_modules.insert(meta_modules.end(), m.words, m.words + m.nwords);
      const u32* const relocs = reinterpret_cast<const u32*>(m.relocs);
      meta_modules.insert(meta_modules.end(), relocs, relocs + 4 * static_cast<size_t>(m.nrelocs));
    }
    const std::vector<u32> anchors = MakeAnchors(list.modules, fixed.segments);
    meta_modules.insert(meta_modules.end(), anchors.begin(), anchors.end());
  }
  const bool full = m_aot->link_keys.size() == LINKS_MAX;
  const std::vector<u8> meta = AotImageMeta(&code, meta_blocks, nblocks, meta_modules);
  const bool bad = failed || unresolved || unhandled || differs || full;
  fprintf(
      stderr,
      "JitArm64 AOT static: %u blocks, %zu bytes of code, %zu links%s; %u failed, %u with a host "
      "address, %u with no base-relative code, %u not the same for two bases; %.1f s\n",
      nblocks, code.size(), m_aot->link_keys.size(), full ? " (the table is full)" : "", failed,
      unresolved, unhandled, differs,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  if (!bad)
    AotWriteImage(code, meta);
  fflush(stderr);
  std::_Exit(bad ? 3 : 0);
}
