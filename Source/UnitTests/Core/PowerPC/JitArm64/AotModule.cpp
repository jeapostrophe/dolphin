// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Base-relative code (JitArm64_AotModules.cpp): a module's blocks, compiled once for an address the
// module is never at, run in two copies of it at two others, called by turns, and leave at every
// moment what the Cached Interpreter leaves.

#include <array>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Common/CommonTypes.h"
#include "Common/Config/Config.h"
#include "Common/FileUtil.h"
#include "Core/ConfigManager.h"
#include "Core/Core.h"
#include "Core/CoreTiming.h"
#include "Core/HW/CPU.h"
#include "Core/HW/Memmap.h"
#include "Core/PowerPC/CachedInterpreter/CachedInterpreter.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/JitInterface.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"
#include "UICommon/UICommon.h"

#include <gtest/gtest.h>

using namespace JitArm64Aot;

namespace
{
constexpr u32 MAIN = 0x3000;
constexpr u32 TEXT = 0x40;  // the module's text, and its data 0x9ff0 bytes in: below, HA carries
constexpr u32 DATA = 0x9ff0;
constexpr u32 COMPILED_AT = 0x001147a0;
constexpr std::array<u32, 2> COPIES = {0x000447a0, 0x0005bc60};
constexpr u32 LO = R_PPC_ADDR16_LO, HI = R_PPC_ADDR16_HI, HA = R_PPC_ADDR16_HA, REL24 = R_PPC_REL24;

constexpr u32 D(u32 op, u32 rd, u32 ra, u32 imm)
{
  return op << 26 | rd << 21 | ra << 16 | (imm & 0xffff);
}
constexpr u32 ADDIC_RC = 13, ADDI = 14, ADDIS = 15, ORI = 24, LWZ = 32, LWZU = 33, LBZ = 34,
              STW = 36, STWU = 37, LHA = 42, LFS = 48, LFD = 50, STFS = 52, LFSU = 49, STFSU = 53;
constexpr u32 BL = 0x48000001, BLR = 0x4e800020, NOP = 0x60000000;
constexpr u32 MFLR(u32 r)
{
  return 0x7c0802a6 | r << 21;
}
constexpr u32 MTLR(u32 r)
{
  return 0x7c0803a6 | r << 21;
}

struct Code
{
  std::vector<u32> words;
  std::vector<ModuleReloc> relocs;
  void Op(u32 word) { words.push_back(word); }
  // an op whose immediate, or branch, is to `target`, an offset in the module
  void Op(u32 word, u32 type, u32 target)
  {
    relocs.push_back({Here(), type, 0, target});
    words.push_back(word);
  }
  u32 Here() const { return TEXT + 4 * static_cast<u32>(words.size()); }
  Module Get() const
  {
    Module m;
    m.text = TEXT;
    m.words = words.data();
    m.nwords = static_cast<u32>(words.size());
    m.relocs = relocs.data();
    m.nrelocs = static_cast<u32>(relocs.size());
    return m;
  }
};

// Every handler that takes a moving immediate, a call and a loop inside the module, and the return
// addresses kept in a register
Code TestCode()
{
  Code c;
  const u32 leaf = TEXT + 4 * 29;
  c.Op(MFLR(5));
  c.Op(D(ADDIS, 3, 0, 0), HA, DATA);
  c.Op(D(LWZ, 4, 3, 0), LO, DATA);
  c.Op(D(LWZU, 6, 3, 0), LO, DATA + 4);
  c.Op(D(ADDIS, 8, 0, 0), HA, DATA + 0x20);
  c.Op(D(ADDI, 8, 8, 0), LO, DATA + 0x20);
  c.Op(D(ADDIS, 9, 0, 0), HI, DATA + 0x8000);
  c.Op(D(ADDIS, 9, 9, 0), HA, DATA);
  c.Op(D(ADDIC_RC, 10, 8, 0), LO, DATA);
  c.Op(D(ADDIS, 18, 0, 1));  // a constant base under a moving immediate
  c.Op(D(LWZU, 19, 18, 0), LO, DATA);
  c.Op(D(ADDIS, 9, 0, 0), HA, DATA);
  c.Op(D(LFSU, 0, 9, 0), LO, DATA + 12);
  c.Op(D(ADDIS, 9, 0, 0), HA, DATA);
  c.Op(D(STFSU, 0, 9, 0), LO, DATA + 0x30);
  c.Op(D(ADDIS, 9, 0, 0), HA, DATA);
  c.Op(D(LFS, 1, 9, 0), LO, DATA + 8);
  c.Op(D(LFD, 2, 9, 0), LO, DATA + 16);
  c.Op(D(STFS, 1, 9, 0), LO, DATA + 0x24);
  c.Op(D(LBZ, 11, 9, 0), LO, DATA + 1);
  c.Op(D(LHA, 12, 9, 0), LO, DATA + 6);
  c.Op(D(STW, 5, 9, 0), LO, DATA + 0x28);
  c.Op(BL, REL24, leaf);
  c.Op(D(STWU, 7, 9, 0), LO, DATA + 0x2c);
  c.Op(0x34e7ffff);  // addic. r7, r7, -1
  c.Op(0x4082fff4);  // bne -12: the stwu's bl again
  c.Op(MTLR(5));
  c.Op(BLR);
  c.Op(NOP);
  EXPECT_EQ(c.Here(), leaf);
  c.Op(MFLR(13));
  c.Op(D(ADDIS, 9, 0, 0), HA, DATA);
  c.Op(D(ADDI, 14, 14, 1));
  c.Op(BLR);
  for (u32 i = 0; i < ANCHOR_WORDS; i++)
    c.Op(D(ADDI, 0, 0, 0x100 + i));  // never run: what the module is found by
  return c;
}

struct Snapshot
{
  u32 pc, lr, ctr, cr, ca;
  std::array<u32, 32> gpr;
  std::array<u64, 6> ps;
  std::vector<u8> data;
  bool operator==(const Snapshot&) const = default;
};
std::vector<Snapshot> s_snapshots;

void SetState(Core::System& system, CPU::State state)
{
  *const_cast<CPU::State*>(system.GetCPU().GetStatePtr()) = state;
}

void Look(Core::System& system, u64 last, s64)
{
  const auto& ppc = system.GetPPCState();
  Snapshot s{ppc.pc, ppc.spr[SPR_LR], ppc.spr[SPR_CTR], ppc.cr.Get(), ppc.xer_ca, {}, {}, {}};
  std::copy_n(ppc.gpr, 32, s.gpr.begin());
  for (u32 i = 0; i < 6; i++)
    s.ps[i] = i % 2 ? ppc.ps[i / 2].PS1AsU64() : ppc.ps[i / 2].PS0AsU64();
  for (const u32 copy : COPIES)
  {
    const u8* const ram = system.GetMemory().GetRAM() + copy + DATA;
    s.data.insert(s.data.end(), ram, ram + 0x40);
  }
  s_snapshots.push_back(std::move(s));
  if (last)
    SetState(system, CPU::State::Stepping);
}

class TestJit : public JitArm64
{
public:
  using JitArm64::JitArm64;
  // The module's blocks at `entries` compiled for COMPILED_AT, and this JIT their image's loader.
  // Returns the ops found with no base-relative code.
  u32 MakeImage(const Module& module, const std::vector<u32>& entries)
  {
    m_aot->modules = {module};
    m_aot->link_stub_size = MODULE_LINK_STUB_SIZE;
    std::unordered_map<u32, u32> words;
    for (u32 offset = module.text; module.Holds(offset); offset += 4)
      words[COMPILED_AT + offset] = module.WordAt(offset, COMPILED_AT);
    m_mmu.SetAotFetchOverride(&words);
    m_aot->unit_module = 0;
    m_aot->unit_base = COMPILED_AT;
    u32 unhandled = 0;
    for (const u32 entry : entries)
    {
      Jit(COMPILED_AT + entry, false);
      unhandled += m_aot->unhandled_in_unit;
      const JitBlock& b = *m_aot_last_block;
      const u32 count = static_cast<u32>(m_aot->facts.size() / 4);
      m_blocks.push_back({entry, ModuleFlags(0, b.feature_flags),
                          static_cast<u32>(b.normalEntry - GetRegionPtr()),
                          static_cast<u32>(m_facts.size())});
      m_facts.push_back(count);
      m_facts.insert(m_facts.end(), m_aot->facts.begin(), m_aot->facts.end());
    }
    m_aot->disc_blocks = m_blocks;  // the entries come in order
    m_aot->disc_facts = m_facts;
    m_aot->unit_module = -1;
    m_mmu.SetAotFetchOverride(nullptr);
    const u32 at = module.nwords - ANCHOR_WORDS;
    m_aot->anchors[Fnv64(module.words + at, 4 * ANCHOR_WORDS)] = {0, module.text + 4 * at};
    m_aot->image_code = GetRegionPtr();
    m_aot->image_code_size = total_region_size;
    blocks.SetImageCode(GetRegionPtr(), GetRegionPtr() + total_region_size);
    blocks.Clear();
    blocks.ClearRangesToFree();
    m_aot->mode = Mode::Interp;
    AotStartInterpreter();
    return unhandled;
  }
  bool Reads(const std::vector<u32>& records, u32 nblocks)
  {
    m_aot = std::make_unique<State>();
    std::string why;
    return AotReadDiscRecords(records.data(), records.data() + records.size(), nblocks, &why);
  }
  std::optional<u32> Word(u32 address, s32 module) const
  {
    return AotFileWord(address, module, COPIES[1]);
  }
  void RunInterpreted()
  {
    CachedInterpreter ci(m_system);
    ci.SetJitTiming(this);
    ci.Init();
    ci.Run();
    ci.Shutdown();
  }
  const State& Aot() const { return *m_aot; }

private:
  std::vector<DiscBlock> m_blocks;
  std::vector<u32> m_facts;
};

struct Result
{
  std::vector<Snapshot> snapshots;
  u64 installs = 0, moves = 0, interpreted = 0;
  u32 unhandled = 0;
};

// `turns`: which copy each turn of the main loop calls. `poke`: a word of the first copy's text
// changed, by offset.
Result RunProgram(const Code& code, const std::vector<u32>& entries, const std::vector<u32>& turns,
                  bool image, std::pair<u32, u32> poke = {}, bool reload = false)
{
  auto& system = Core::System::GetInstance();
  const std::string profile = File::CreateTempDir();
  Core::DeclareAsCPUThread();
  UICommon::SetUserDirectory(profile);
  Config::Init();
  SConfig::Init();
  auto& memory = system.GetMemory();
  memory.Init();
  auto& power_pc = system.GetPowerPC();
  power_pc.Init(PowerPC::CPUCore::Interpreter);
  auto& timing = system.GetCoreTiming();
  timing.Init();

  JitArm64Aot::Settings settings;
  settings.mode = Mode::Shape;
  settings.log = "/dev/null";
  Configure(settings);
  auto owned = std::make_unique<TestJit>(system);
  TestJit& jit = *owned;
  system.GetJitInterface().SetJit(std::move(owned));
  jit.Init();

  const Module module = code.Get();
  for (const u32 copy : COPIES)
  {
    for (u32 offset = TEXT; module.Holds(offset); offset += 4)
      memory.Write_U32(module.WordAt(offset, copy), copy + offset);
    for (u32 i = 0; i < 16; i++)
      memory.Write_U32(0x3f8f1200 + 0x00c0f1e3 * i, copy + DATA + 4 * i);
  }
  if (poke.first)
    memory.Write_U32(poke.second, COPIES[0] + poke.first);
  // The main loop: each turn loads the copy's entry, sets r7 (the module's own loop) and calls it
  u32 at = MAIN;
  const auto put = [&](u32 word) { memory.Write_U32(word, at), at += 4; };
  for (const u32 copy : turns)
  {
    // reload: this copy's first word written, the other's wiped, as a load over it would
    for (const u32 which : reload ? std::vector<u32>{1 - copy, copy} : std::vector<u32>{})
    {
      put(D(ADDIS, 16, 0, (COPIES[which] + TEXT) >> 16));
      put(D(ORI, 16, 16, (COPIES[which] + TEXT) & 0xffff));
      put(D(STW, which == copy ? 17 : 14, 16, 0));
      put(0x7c0007ac | 16 << 11);  // icbi 0, r16
    }
    put(D(ADDIS, 15, 0, (COPIES[copy] + TEXT) >> 16));
    put(D(ORI, 15, 15, (COPIES[copy] + TEXT) & 0xffff));
    put(0x7de903a6);  // mtctr r15
    put(D(ADDI, 7, 0, 3));
    put(0x4e800421);  // bctrl
  }
  put(0x48000000);  // b .

  Result result;
  if (image)
    result.unhandled = jit.MakeImage(module, entries);
  auto& ppc = system.GetPPCState();
  ppc.pc = ppc.npc = MAIN;
  ppc.msr.FP = 1;
  ppc.gpr[17] = code.words[0];

  s_snapshots.clear();
  auto* look = timing.RegisterEvent("look", Look);
  ppc.downcount = 0;
  timing.Advance();
  // often, at odd times, and to well past the end
  const u32 looks = 40 * static_cast<u32>(turns.size());
  for (u32 i = 1; i <= looks; i++)
    timing.ScheduleEvent(7 * i, look, i == looks);
  SetState(system, CPU::State::Running);
  if (image)
    jit.Run();
  else
    jit.RunInterpreted();
  result.snapshots = s_snapshots;
  result.installs = jit.Aot().stats.installs;
  result.moves = jit.Aot().stats.module_moves;
  result.interpreted = jit.Aot().stats.interp_blocks;

  SetState(system, CPU::State::PowerDown);
  system.GetJitInterface().Shutdown();
  Configure({});
  timing.Shutdown();
  power_pc.Shutdown();
  memory.Shutdown();
  SConfig::Shutdown();
  Config::Shutdown();
  Core::UndeclareAsCPUThread();
  File::DeleteDirRecursively(profile);
  return result;
}

// Each op of the text may start a block
std::vector<u32> AllEntries(const Code& code)
{
  std::vector<u32> entries;
  for (u32 i = 0; i + ANCHOR_WORDS < code.words.size(); i++)
    entries.push_back(TEXT + 4 * i);
  return entries;
}

void ExpectSame(const Result& got, const Result& want)
{
  ASSERT_EQ(got.snapshots.size(), want.snapshots.size());
  for (size_t i = 0; i < got.snapshots.size(); i++)
  {
    ASSERT_TRUE(got.snapshots[i] == want.snapshots[i])
        << "look " << i << ": pc " << std::hex << got.snapshots[i].pc << ", want "
        << want.snapshots[i].pc;
  }
}
}  // namespace

// One copy, then the other, then the first again: the newest base wins each time.
TEST(JitArm64AotModule, RunsAtEachBase)
{
  const Code code = TestCode();
  const std::vector<u32> turns = {0, 0, 1, 1, 0, 0};
  const Result image = RunProgram(code, AllEntries(code), turns, true);
  EXPECT_EQ(image.unhandled, 0u);
  EXPECT_EQ(image.moves, 2u);
  EXPECT_EQ(image.installs, 6u);  // its two blocks, anew at each of the three
  const Result interpreted = RunProgram(code, {}, turns, false);
  // the loop really ran, in both copies
  EXPECT_EQ(interpreted.snapshots.back().gpr[14], 18u);
  ExpectSame(image, interpreted);
}

// Two copies called by turns: past the bound on moves the other one is interpreted, still right.
TEST(JitArm64AotModule, FlippingEndsInterpreted)
{
  const Code code = TestCode();
  std::vector<u32> turns;
  for (u32 i = 0; i < 40; i++)
    turns.push_back(i % 2);
  const Result image = RunProgram(code, AllEntries(code), turns, true);
  EXPECT_EQ(image.moves, 16u);
  EXPECT_GT(image.interpreted, 41u);  // the main loop's blocks, and more
  ExpectSame(image, RunProgram(code, {}, turns, false));
}

// The same turns, each copy loaded over the other's ruin: no flipping, so no bound.
TEST(JitArm64AotModule, ReloadsAreNotCounted)
{
  const Code code = TestCode();
  std::vector<u32> turns;
  for (u32 i = 0; i < 40; i++)
    turns.push_back(i % 2);
  const Result image = RunProgram(code, AllEntries(code), turns, true, {}, true);
  EXPECT_EQ(image.moves, 39u);
  ExpectSame(image, RunProgram(code, {}, turns, false, {}, true));
}

// A disc image's records cut short anywhere, or naming a module they lack, are refused, never read
// past.
TEST(JitArm64AotModule, RecordsCutShortAreRefused)
{
  Core::DeclareAsCPUThread();
  auto& system = Core::System::GetInstance();
  TestJit jit(system);
  const Code code = TestCode();
  const Module m = code.Get();
  std::vector<u32> records = {1, 0x80004000, 2, NOP, BLR, 1, m.text, m.nwords, m.nrelocs};
  records.insert(records.end(), m.words, m.words + m.nwords);
  const u32* const relocs = reinterpret_cast<const u32*>(m.relocs);
  records.insert(records.end(), relocs, relocs + 4 * m.nrelocs);
  records.insert(records.end(), {1, 0x1234, 0x5678, 0, TEXT});               // the anchors
  records.insert(records.end(), {5, 1, 1, 0x80004000, 32, 1});               // the facts
  records.insert(records.end(), {0x80004000, 3, 0, 1, TEXT, 0x103, 64, 0});  // the blocks
  EXPECT_TRUE(jit.Reads(records, 2));
  EXPECT_EQ(jit.Word(0x80004004, -1), BLR);
  EXPECT_EQ(jit.Word(0x00004004, -1), BLR);  // translation is off
  EXPECT_EQ(jit.Word(0x80004008, -1), std::nullopt);
  EXPECT_EQ(jit.Word(COPIES[1] + TEXT + 4, 0), m.WordAt(TEXT + 4, COPIES[1]));
  EXPECT_EQ(jit.Word(COPIES[1] + TEXT + 4, -1), std::nullopt);
  for (size_t n = 0; n < records.size(); n++)
    EXPECT_FALSE(jit.Reads({records.begin(), records.begin() + n}, 2)) << n;
  EXPECT_FALSE(jit.Reads(records, 1));
  records[records.size() - 3] = 0x203;
  EXPECT_FALSE(jit.Reads(records, 2));
  Core::UndeclareAsCPUThread();
}

// Past a branch's reach its word holds another target: the emit must not compile there.
TEST(JitArm64AotModule, BranchReach)
{
  Code code;
  code.relocs.push_back({TEXT, REL24, 1, 0x80004000});
  code.words.push_back(BL);
  EXPECT_TRUE(code.Get().BranchesReach(0x80834700));
  EXPECT_FALSE(code.Get().BranchesReach(0x90834700));
}

// A copy with one word changed: the blocks that hold it are not the module's.
TEST(JitArm64AotModule, ChangedWordIsNotInstalled)
{
  const Code code = TestCode();
  const std::pair<u32, u32> poke = {TEXT + 4 * 31, D(ADDI, 14, 14, 5)};
  const std::vector<u32> turns = {0, 0, 1};
  const Result image = RunProgram(code, AllEntries(code), turns, true, poke);
  const Result interpreted = RunProgram(code, {}, turns, false, poke);
  EXPECT_EQ(interpreted.snapshots.back().gpr[14], 33u);
  ExpectSame(image, interpreted);
}

// An op with a moving immediate and no base-relative handler is named, never compiled for the one
// base in silence.
TEST(JitArm64AotModule, UnhandledOperandIsRefused)
{
  Code code;
  code.Op(D(ADDIS, 3, 0, 0), HI, DATA);
  code.Op(D(ORI, 3, 3, 0), LO, DATA);
  code.Op(BLR);
  for (u32 i = 0; i < ANCHOR_WORDS; i++)
    code.Op(D(ADDI, 0, 0, i));
  EXPECT_GT(RunProgram(code, {TEXT}, {1}, true).unhandled, 0u);
}
