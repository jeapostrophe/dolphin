// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// JitArm64::AotSkipWait (JitArm64_Aot.cpp, "Waits"): a guest loop that polls memory across two
// blocks, run to every timing check it can be interrupted at, ends as the loop turned one turn at
// a time does. The loop turned is the same program with a `nop` that the skip knows replaced by an
// op of the same cost that it does not (`ori r7, r7, 0`), and the program itself on the Cached
// Interpreter as an image's misses run on it.

#include <memory>
#include <utility>
#include <vector>

#include "Common/CommonTypes.h"
#include "Common/Config/Config.h"
#include "Common/FileUtil.h"
#include "Common/Swap.h"
#include "Core/ConfigManager.h"
#include "Core/Core.h"
#include "Core/CoreTiming.h"
#include "Core/HW/CPU.h"
#include "Core/HW/MMIO.h"
#include "Core/HW/Memmap.h"
#include "Core/PowerPC/CachedInterpreter/CachedInterpreter.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/JitInterface.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"
#include "UICommon/UICommon.h"

#include <fmt/format.h>
#include <gtest/gtest.h>

namespace
{
constexpr u32 A = 0x3000, B = A + 0x14;  // the loop's two blocks, in real mode
constexpr u32 DATA = 0x10000;
constexpr u32 MMIO_POLLED = 0x0C003F00;  // no device's register
constexpr u32 NOP = 0x60000000, UNKNOWN_NOP = 0x60E70000;

constexpr u32 D(u32 op, u32 rd, u32 ra, u32 imm)
{
  return op << 26 | rd << 21 | ra << 16 | (imm & 0xFFFF);
}
constexpr u32 LWZ = 32, LBZ = 34, LHZ = 40, LHA = 42, STW = 36, STB = 38, CMPLWI = 10, CMPWI = 11, ADDI = 14;
constexpr u32 BR(u32 from, u32 to)
{
  return 18u << 26 | ((to - from) & 0x03FFFFFC);
}
// `bi`: the CR bit; `on`: branch when it is set
constexpr u32 BC(bool on, u32 bi, u32 from, u32 to)
{
  return D(16, on ? 12 : 4, bi, (to - from) & 0xFFFC);
}
enum : u32
{
  LT = 0,
  GT = 1,
  EQ = 2,
};

// A: load, compare, to B while the wait holds, else count for good. B: load, compare, `slot`, to A
// while the wait holds, else count and to A all the same (which puts A's words in B's block).
struct Loop
{
  u32 load_a, compare_a, load_b, compare_b;
  bool on_a, on_b;
  u32 bit_a, bit_b;
  std::vector<u32> Words(u32 slot) const
  {
    return {load_a, compare_a, BC(on_a, bit_a, A + 8, B), D(ADDI, 5, 5, 1), BR(A + 0x10, A + 0xC),
            load_b, compare_b, slot, BC(on_b, bit_b, B + 0xC, A), D(ADDI, 6, 6, 1),
            BR(B + 0x14, A)};
  }
};

// The game's own (Sin & Punishment: Star Successor, 0x800380F4 and 0x80038114): two bytes, one
// register, both zero.
constexpr Loop BYTES = {D(LBZ, 0, 28, 4), D(CMPWI, 0, 0, 0), D(LBZ, 0, 28, 8), D(CMPWI, 0, 0, 0),
                        true,             true,              EQ,               EQ};
// Values a wait allows many of, in registers of their own: r3 >= 5 unsigned, r4 < -1.
constexpr Loop HALVES = {
    D(LHZ, 3, 28, 4), D(CMPLWI, 1 << 2, 3, 5), D(LHA, 4, 28, 8), D(CMPWI, 0, 4, 0xFFFF),
    false,            true,                    4 + LT,           LT};
constexpr Loop WORDS = {
    D(LWZ, 3, 28, 4), D(CMPWI, 0, 3, 0xFFF0), D(LWZ, 4, 28, 8), D(CMPLWI, 0, 4, 0x8000),
    true,             false,                  GT,               GT};

struct Poke
{
  s64 at;
  u32 address, word;
};

struct Snapshot
{
  s64 time;
  u32 pc, cr;
  std::vector<u32> gpr;
  bool operator==(const Snapshot&) const = default;
};

std::vector<Poke> s_pokes;
std::vector<Snapshot> s_snapshots;
s64 s_end;

void Take(Core::System& system, s64 time)
{
  const auto& ppc = system.GetPPCState();
  s_snapshots.push_back({time, ppc.pc, ppc.cr.Get(), {ppc.gpr, ppc.gpr + 32}});
}

void PokeEvent(Core::System& system, u64 i, s64 late)
{
  const Poke& poke = s_pokes[i];
  Take(system, poke.at + late);
  system.GetMemory().Write_U32(poke.word, poke.address);
}

void SetState(Core::System& system, CPU::State state)
{
  *const_cast<CPU::State*>(system.GetCPU().GetStatePtr()) = state;
}

void EndEvent(Core::System& system, u64, s64 late)
{
  Take(system, s_end + late);
  SetState(system, CPU::State::Stepping);
}

class TestJit : public JitArm64
{
public:
  using JitArm64::JitArm64;
  u64 Waits() const { return m_aot->stats.waits; }
  void RunInterpreted()
  {
    CachedInterpreter ci(m_system);
    ci.SetJitTiming(this);
    ci.Init();
    ci.Run();
    ci.Shutdown();
  }
};

struct Result
{
  std::vector<Snapshot> snapshots;
  u64 waits;
};

struct Program
{
  std::vector<u32> words;
  u32 a = 0, b = 0;  // the polled words, at DATA + 4 and DATA + 8
  u32 r28 = DATA;
  u32 start = A;
  std::vector<Poke> pokes = {};
  std::vector<std::pair<u32, u32>> data = {};  // more words: address, value
  int mmio_reads = 0;  // the reads MMIO_POLLED answers 0 to
};

enum class On
{
  Jit,
  Interpreter,
};

Result RunProgram(const Program& p, On on)
{
  auto& system = Core::System::GetInstance();
  const std::string profile = File::CreateTempDir();
  Core::DeclareAsCPUThread();
  UICommon::SetUserDirectory(profile);
  Config::Init();
  SConfig::Init();
  auto& memory = system.GetMemory();
  memory.Init();
  memory.InitMMIO(system);
  int reads = 0;
  memory.GetMMIOMapping()->Register(
      MMIO_POLLED + 4, MMIO::ComplexRead<u32>([&](Core::System&, u32) {
        return ++reads > p.mmio_reads ? 1u : 0u;
      }),
      MMIO::InvalidWrite<u32>());
  auto& power_pc = system.GetPowerPC();
  power_pc.Init(PowerPC::CPUCore::Interpreter);
  auto& timing = system.GetCoreTiming();
  timing.Init();

  JitArm64Aot::Settings settings;
  settings.mode = JitArm64Aot::Mode::Shape;
  settings.log = "/dev/null";
  JitArm64Aot::Configure(settings);
  auto owned = std::make_unique<TestJit>(system);
  TestJit& jit = *owned;
  system.GetJitInterface().SetJit(std::move(owned));
  jit.Init();

  for (size_t i = 0; i < p.words.size(); i++)
    memory.Write_U32(p.words[i], A + 4 * static_cast<u32>(i));
  memory.Write_U32(p.a, DATA + 4);
  memory.Write_U32(p.b, DATA + 8);
  for (const auto& [address, word] : p.data)
    memory.Write_U32(word, address);
  auto& ppc = system.GetPPCState();
  ppc.pc = ppc.npc = p.start;
  ppc.gpr[28] = p.r28;

  s_pokes = p.pokes;
  s_snapshots.clear();
  s_end = 500 + (p.pokes.empty() ? 0 : p.pokes[0].at);  // at every check of a turn, too
  auto* poke = timing.RegisterEvent("poke", PokeEvent);
  auto* end = timing.RegisterEvent("end", EndEvent);
  ppc.downcount = 0;
  timing.Advance();  // time 0 is here
  const s64 start = timing.GetTicks();
  for (size_t i = 0; i < s_pokes.size(); i++)
    timing.ScheduleEvent(s_pokes[i].at, poke, i);
  timing.ScheduleEvent(s_end, end);
  EXPECT_EQ(start, static_cast<s64>(timing.GetTicks()));
  SetState(system, CPU::State::Running);
  if (on == On::Jit)
    jit.Run();
  else
    jit.RunInterpreted();
  Result result{s_snapshots, jit.Waits()};

  SetState(system, CPU::State::PowerDown);
  system.GetJitInterface().Shutdown();
  JitArm64Aot::Configure({});
  timing.Shutdown();
  power_pc.Shutdown();
  memory.Shutdown();
  SConfig::Shutdown();
  Config::Shutdown();
  Core::UndeclareAsCPUThread();
  File::DeleteDirRecursively(profile);
  return result;
}

std::string Text(const std::vector<Snapshot>& snapshots)
{
  std::string s;
  for (const Snapshot& x : snapshots)
  {
    s += fmt::format("\n  at {}: pc {:x} cr {:08x} r0 {:x} r3 {:x} r4 {:x} r5 {} r6 {}", x.time, x.pc,
                     x.cr, x.gpr[0], x.gpr[3], x.gpr[4], x.gpr[5], x.gpr[6]);
  }
  return s;
}

void ExpectSame(const Result& got, const Result& want, const std::string& what)
{
  EXPECT_TRUE(got.snapshots == want.snapshots)
      << what << "\n skipped:" << Text(got.snapshots) << "\n turned:" << Text(want.snapshots);
}

// `loop` waiting on (a, b), and each poke in turn at every check a turn has, from either block:
// skipped in the JIT, and as it is turned.
void CheckWait(const Loop& loop, u32 a, u32 b, const std::vector<Poke>& pokes)
{
  for (const u32 start : {A, B})
  {
    for (const Poke& poke : pokes)
    {
      for (s64 at = 100; at < 116 && !::testing::Test::HasFailure(); at++)
      {
        Program p{loop.Words(NOP), a, b, DATA, start, {{at, poke.address, poke.word}}};
        const Result skipped = RunProgram(p, On::Jit);
        EXPECT_GE(skipped.waits, 1u);
        const std::string what =
            fmt::format("from {:x}, [{:x}] = {:x} at {}", start, poke.address, poke.word, at);
        ExpectSame(skipped, RunProgram(p, On::Interpreter), what + ", interpreted");
        p.words = loop.Words(UNKNOWN_NOP);
        const Result turned = RunProgram(p, On::Jit);
        EXPECT_EQ(turned.waits, 0u);
        ExpectSame(skipped, turned, what);
      }
    }
  }
}

// A loop with something in it that a skipped turn would lose: compiled with no skip, and as the
// interpreter runs it.
void CheckNoWait(const std::vector<u32>& words, u32 a = 0, u32 b = 0, u32 poke = 0x01000000)
{
  for (s64 at = 100; at < 116; at++)
  {
    const Program p{words, a, b, DATA, A, {{at, DATA + 4, poke}}};
    const Result jit = RunProgram(p, On::Jit);
    EXPECT_EQ(jit.waits, 0u);
    ExpectSame(jit, RunProgram(p, On::Interpreter), fmt::format("at {}", at));
  }
}
}  // namespace

// The poke of the first byte lands on every check, the one between the two reads among them: there
// B goes back to A with its own byte still 0 and time left, and only a skip that reads A's byte
// again sees that the wait is over.
TEST(JitArm64AotWait, Bytes)
{
  CheckWait(BYTES, 0, 0, {{0, DATA + 4, 0x01000000}, {0, DATA + 8, 0x01000000}});
}

// A poke that changes a polled value and not the wait must reach its register: r3 7 to 9, r4 -3 to
// -9; then the pokes that end it.
TEST(JitArm64AotWait, HalvesOfManyValues)
{
  CheckWait(HALVES, 0x00070000, 0xFFFD0000,
            {{0, DATA + 4, 0x00090000}, {0, DATA + 8, 0xFFF70000}, {0, DATA + 4, 0x00040000},
             {0, DATA + 8, 0xFFFF0000}});
}

TEST(JitArm64AotWait, WordsOfManyValues)
{
  CheckWait(WORDS, 0x00000007, 0x00000123,
            {{0, DATA + 4, 0x12345678}, {0, DATA + 8, 0x8000}, {0, DATA + 4, 0xFFFFFFF0},
             {0, DATA + 8, 0x80000000}});
}

TEST(JitArm64AotWait, CounterIsTurned)
{
  CheckNoWait(BYTES.Words(D(ADDI, 6, 6, 1)));
}

TEST(JitArm64AotWait, StoreIsTurned)
{
  CheckNoWait(BYTES.Words(D(STB, 5, 28, 12)));
}

// B follows a list to its end: `[r28 + 8]` is not 0 until the last node, whatever it is now
TEST(JitArm64AotWait, MovingBaseIsTurned)
{
  Loop loop = BYTES;
  loop.load_b = D(LWZ, 28, 28, 8);
  loop.compare_b = D(CMPLWI, 0, 28, 0);
  loop.on_b = false;
  Program p{loop.Words(NOP), 0, DATA + 0x20};
  for (u32 node = 1; node < 20; node++)
    p.data.emplace_back(DATA + 0x20 * node + 8, node == 19 ? 0 : DATA + 0x20 * (node + 1));
  const Result jit = RunProgram(p, On::Jit);
  EXPECT_EQ(jit.waits, 0u);
  EXPECT_GT(jit.snapshots.back().gpr[6], 0u);
  ExpectSame(jit, RunProgram(p, On::Interpreter), "moving base");
}

// The block goes on past the loop, changes r3 and what is polled, and branches back into its own
// loop: at the second copy of the exit r3 is not what a turn leaves.
TEST(JitArm64AotWait, SecondCopyOfTheExitIsTurned)
{
  constexpr u32 S = A, T = A + 0x10;
  const std::vector<u32> words = {
      D(LWZ, 3, 28, 8), D(CMPLWI, 0, 3, 5), BC(true, LT, S + 8, T), BR(S + 0xC, T),
      D(LBZ, 5, 28, 4), D(CMPWI, 0, 5, 0),  BC(true, EQ, T + 8, S), D(ADDI, 3, 0, 2),
      D(STW, 3, 28, 8), D(ADDI, 3, 0, 1),   D(ADDI, 5, 0, 0),       D(STB, 5, 28, 4),
      BR(T + 0x20, S + 4)};
  for (s64 at = 40; at < 56; at++)
  {
    const Program p{words, 0x01000000, 7, DATA, S, {{at, DATA + 0x100, 0}}};
    ExpectSame(RunProgram(p, On::Jit), RunProgram(p, On::Interpreter), fmt::format("at {}", at));
  }
}

// B compares the word A loaded. Poked 5 to -5 between the two, the wait goes on and B's field is
// still 5's: a turn skipped would have compared again.
TEST(JitArm64AotWait, CompareOfTheOtherBlocksLoadIsTurned)
{
  Loop loop = WORDS;
  loop.compare_a = D(CMPWI, 0, 3, 0);
  loop.on_a = false;
  loop.bit_a = EQ;
  loop.compare_b = D(CMPWI, 1 << 2, 3, 0);
  loop.on_b = false;
  loop.bit_b = 4 + EQ;
  CheckNoWait(loop.Words(NOP), 5, 0, 0xFFFFFFFB);
}

// A device's register may answer the next read otherwise, with no event: found at the skip
TEST(JitArm64AotWait, NonRamLoadIsTurned)
{
  Loop loop = BYTES;
  loop.load_a = D(LWZ, 0, 27, 4);
  Program p{loop.Words(NOP), 0, 0};
  p.words.insert(p.words.end(), {D(15, 27, 0, MMIO_POLLED >> 16), D(ADDI, 27, 27, MMIO_POLLED & 0xFFFF),
                                 BR(A + 0x34, A)});  // lis, addi, b A
  p.start = A + 0x2C;
  p.mmio_reads = 20;
  const Result jit = RunProgram(p, On::Jit);
  EXPECT_GE(jit.waits, 1u);
  EXPECT_GT(jit.snapshots.back().gpr[5], 100u);  // the 21st read ended the wait long before the end
  ExpectSame(jit, RunProgram(p, On::Interpreter), "mmio");
}
