// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// The form of the blocks of an image made from the disc (JitArm64_AotForm.cpp): guest
// programs run from such an image, looked at often and at odd times, leave at every look what the
// Cached Interpreter leaves; and the calls that would hide a mechanism that does nothing are
// counted.

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Common/CommonTypes.h"
#include "Core/Config/MainSettings.h"
#include "Core/CoreTiming.h"
#include "Core/HW/MMIO.h"
#include "Core/HW/Memmap.h"
// (before gtest, whose TEST is a function of Dolphin's emitters)
#include "AotImage.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"

#include <fmt/format.h>
#include <gtest/gtest.h>

namespace
{
constexpr u32 MAIN = 0x3000;
constexpr u32 DATA = 0x10000;
constexpr u32 MMIO_READ = 0x0C003F04;  // no device's register

constexpr u32 D(u32 op, u32 rd, u32 ra, u32 imm)
{
  return op << 26 | rd << 21 | ra << 16 | (imm & 0xffff);
}
constexpr u32 X(u32 op, u32 rd, u32 ra, u32 rb, u32 sub)
{
  return op << 26 | rd << 21 | ra << 16 | rb << 11 | sub << 1;
}
constexpr u32 PSQ(u32 op, u32 rd, u32 ra, u32 offset)
{
  return op << 26 | rd << 21 | ra << 16 | (offset & 0xfff);  // GQR0, both
}
// frD = frA * frC +- frB
constexpr u32 A(u32 op, u32 rd, u32 ra, u32 rc, u32 rb, u32 sub)
{
  return op << 26 | rd << 21 | ra << 16 | rb << 11 | rc << 6 | sub << 1;
}
constexpr u32 ADDIC_RC = 13, ADDI = 14, ADDIS = 15, ORI = 24, LWZ = 32, LWZU = 33, LBZ = 34,
              STW = 36, STB = 38, LHZ = 40, STH = 44, STMW = 47, LFS = 48, LFD = 50, STFS = 52,
              STFD = 54, PSQ_L = 56, PSQ_ST = 60;
constexpr u32 BLR = 0x4e800020, MFLR = 0x7c0802a6, MTLR = 0x7c0803a6;

// Code from MAIN on, with calls and branches to places named later
class Code
{
public:
  void Op(u32 word) { m_words.push_back(word); }
  u32 Here() const { return MAIN + 4 * static_cast<u32>(m_words.size()); }
  void Label(const std::string& name) { m_labels[name] = Here(); }
  void To(u32 word, const std::string& name)  // b, bl or bc
  {
    m_branches.emplace_back(m_words.size(), name);
    Op(word);
  }
  void Li(u32 rd, u32 value)
  {
    Op(D(ADDIS, rd, 0, value >> 16));
    Op(D(ORI, rd, rd, value));
  }
  u32 At(const std::string& name) const { return m_labels.at(name); }
  std::vector<u32> Words() const
  {
    std::vector<u32> words = m_words;
    for (const auto& [i, name] : m_branches)
    {
      const u32 mask = words[i] >> 26 == 18 ? 0x03fffffc : 0xfffc;
      words[i] |= (m_labels.at(name) - (MAIN + 4 * static_cast<u32>(i))) & mask;
    }
    return words;
  }

private:
  std::vector<u32> m_words;
  std::vector<std::pair<size_t, std::string>> m_branches;
  std::unordered_map<std::string, u32> m_labels;
};
constexpr u32 B = 0x48000000, BL = 0x48000001, BNE = 0x40820000;

struct Program
{
  std::vector<u32> words;
  std::vector<std::pair<u32, u32>> data;  // physical address, word
  bool translated = false;                // data addresses go through the BATs below
  u32 looks = 400, every = 7;
  u32 links_left = 0;  // an image only made: with that many slots of the link table free
};

struct Snapshot
{
  u32 pc, lr, ctr, cr, ca, fpscr;
  std::array<u32, 32> gpr;
  std::array<u64, 64> ps;
  std::vector<u8> data;
  bool operator==(const Snapshot&) const = default;
};

struct Result
{
  std::vector<Snapshot> snapshots;
  u64 installs = 0, interpreted = 0;
  bool links_short = false;
  size_t direct = 0, through_bases = 0;
  // the dispatcher's lookups and timing slices, in the image's run
  u32 lookups = 0, slices = 0;
  size_t deep_at_read = 0, deep_at_slice = 0;  // the most stack below enter_code's, in bytes
};

// DATA's pages by both: see Boot
constexpr std::array<u32, 2> PAGES = {0x40000, 0x80000};
constexpr u32 PAGE = 0x20000, LOGICAL = 0x80000000;

std::vector<Snapshot> s_snapshots;
u32 s_lookups, s_slices;
size_t s_deep_at_read, s_deep_at_slice;

void Look(Core::System& system, u64 last, s64)
{
  const auto& ppc = system.GetPPCState();
  Snapshot s{ppc.pc,
             ppc.spr[SPR_LR],
             ppc.spr[SPR_CTR],
             ppc.cr.Get(),
             ppc.xer_ca,
             ppc.fpscr.Hex & ~0x800u,
             {},
             {},
             {}};
  std::copy_n(ppc.gpr, 32, s.gpr.begin());
  for (u32 i = 0; i < 64; i++)
    s.ps[i] = i % 2 ? ppc.ps[i / 2].PS1AsU64() : ppc.ps[i / 2].PS0AsU64();
  const u8* const ram = system.GetMemory().GetRAM();
  s.data.insert(s.data.end(), ram + DATA, ram + DATA + 0x400);
  // the end of the one page and the start of the other, and what lies past the first in RAM
  s.data.insert(s.data.end(), ram + PAGES[0] + PAGE - 0x100, ram + PAGES[0] + PAGE + 0x100);
  s.data.insert(s.data.end(), ram + PAGES[1] - 0x100, ram + PAGES[1] + 0x100);
  s_snapshots.push_back(std::move(s));
  if (last)
    Machine::SetState(CPU::State::Stepping);
}

size_t Below()
{
  const u8 here = 0;
  return static_cast<const u8*>(Core::System::GetInstance().GetPPCState().stored_stack_pointer) -
         &here;
}

const u8* CountedDispatch(JitBase& jit)
{
  s_lookups++;
  return JitBase::Dispatch(jit);
}

void CountedAdvance()
{
  s_slices++;
  s_deep_at_slice = std::max(s_deep_at_slice, Below());
  CoreTiming::GlobalAdvance();
}

Result RunProgram(const Program& p, bool image)
{
  Machine machine;
  auto& system = machine.system;
  auto& memory = system.GetMemory();
  auto& timing = system.GetCoreTiming();
  memory.InitMMIO(system);
  memory.GetMMIOMapping()->Register(MMIO_READ, MMIO::ComplexRead<u32>([](Core::System&, u32) {
                                      s_deep_at_read = std::max(s_deep_at_read, Below());
                                      return 1u;
                                    }),
                                    MMIO::InvalidWrite<u32>());
  auto& ppc = system.GetPPCState();
  // Two pages that lie together for the guest, LOGICAL and the next, and apart in RAM
  for (u32 i = 0; i < 2; i++)
  {
    ppc.spr[SPR_DBAT0U + 2 * i] = (LOGICAL + i * PAGE) | 3;
    ppc.spr[SPR_DBAT0L + 2 * i] = PAGES[i] | 2;
  }
  system.GetMMU().DBATUpdated();
  HID2(ppc).PSE = 1;
  HID2(ppc).LSQE = 1;
  ppc.msr.Hex = 0;
  ppc.msr.FP = 1;
  ppc.msr.DR = p.translated;
  ppc.feature_flags = p.translated ? FEATURE_FLAG_MSR_DR : static_cast<CPUEmuFeatureFlags>(0);

  Config::SetCurrent(Config::MAIN_FPRF, true);  // as the libretro core has it for any image
  auto& jit = machine.MakeJit<ImageJit>(ImageJit::Emit());

  std::unordered_map<u32, u32> words;
  std::vector<u32> entries;
  for (u32 i = 0; i < p.words.size(); i++)
  {
    memory.Write_U32(p.words[i], MAIN + 4 * i);
    words[MAIN + 4 * i] = p.words[i];
    entries.push_back(MAIN + 4 * i);
  }
  for (u32 i = 0; i < 0x400; i += 4)
    memory.Write_U32(0x3f8f1200 + 0x00c0f1e3 * i, DATA + i);
  for (const u32 at : {PAGES[0] + PAGE, PAGES[1]})
    for (u32 i = 0; i < 0x200; i += 4)
      memory.Write_U32(0x3f000000 + (at << 4) + 0x101 * i, at - 0x100 + i);
  for (const auto& [address, word] : p.data)
    memory.Write_U32(word, address);

  Result result;
  if (p.links_left)
    jit.FillLinks(p.links_left);
  if (image)
  {
    EXPECT_EQ(jit.AddBlocks(words, entries), 0u);
    jit.StartImage({{MAIN, static_cast<u32>(p.words.size()), p.words.data()}});
    // Each lookup counted: the routines' own table finds nothing, and what they call counts
    static const std::vector<const void*> NO_BLOCKS(
        JitBaseBlockCache::FAST_BLOCK_MAP_FALLBACK_ELEMENTS);
    jit.ReplaceImport("fast_block_map_fallback", NO_BLOCKS.data());
    jit.ReplaceImport("JitBase::Dispatch", reinterpret_cast<const void*>(&CountedDispatch));
    jit.ReplaceImport("CoreTiming::GlobalAdvance", reinterpret_cast<const void*>(&CountedAdvance));
    result.direct = jit.Image().direct;
    result.through_bases = jit.Aot().stats.through_bases;
  }

  ppc.pc = ppc.npc = MAIN;
  s_snapshots.clear();
  s_lookups = s_slices = 0;
  s_deep_at_read = s_deep_at_slice = 0;
  auto* look = timing.RegisterEvent("look", Look);
  ppc.downcount = 0;
  timing.Advance();
  for (u32 i = 1; i <= p.looks; i++)
    timing.ScheduleEvent(static_cast<s64>(p.every) * i, look, i == p.looks);
  Machine::SetState(CPU::State::Running);
  if (p.links_left)
    result.links_short = jit.Aot().links_short;
  else if (image)
    jit.Run();
  else
    jit.RunInterpreted();
  result.snapshots = s_snapshots;
  result.installs = jit.Aot().stats.installs;
  result.interpreted = jit.Aot().stats.interp_blocks;
  result.lookups = s_lookups;
  result.slices = s_slices;
  result.deep_at_read = s_deep_at_read;
  result.deep_at_slice = s_deep_at_slice;

  return result;
}

// The image's run, once it is known to leave what the interpreter leaves at every look
Result ExpectAsInterpreted(const Program& p)
{
  const Result image = RunProgram(p, true);
  const Result want = RunProgram(p, false);
  EXPECT_EQ(image.snapshots.size(), want.snapshots.size());
  for (size_t i = 0; i < std::min(image.snapshots.size(), want.snapshots.size()); i++)
  {
    const Snapshot &a = image.snapshots[i], &b = want.snapshots[i];
    if (a == b)
      continue;
    std::string what = fmt::format(
        "look {}: pc {:x}, interpreter {:x}; lr {:x}, {:x}; ctr {:x}, {:x}; cr {:x}, {:x}; ca {}, "
        "{}; fpscr {:x}, {:x}",
        i, a.pc, b.pc, a.lr, b.lr, a.ctr, b.ctr, a.cr, b.cr, a.ca, b.ca, a.fpscr, b.fpscr);
    for (u32 r = 0; r < 32; r++)
      if (a.gpr[r] != b.gpr[r])
        what += fmt::format("; r{} {:x}, {:x}", r, a.gpr[r], b.gpr[r]);
    for (u32 r = 0; r < 64; r++)
      if (a.ps[r] != b.ps[r])
        what += fmt::format("; f{}.{} {:x}, {:x}", r / 2, r % 2, a.ps[r], b.ps[r]);
    for (size_t at = 0; at < a.data.size(); at++)
      if (a.data[at] != b.data[at])
      {
        what += fmt::format("; memory at +{:x}", at);
        break;
      }
    ADD_FAILURE() << what;
    break;
  }
  return image;
}

// A loop of `turns` that calls F, which calls G twice
Code Calls(u32 turns)
{
  Code c;
  c.Op(D(ADDI, 3, 0, turns));
  c.Label("loop");
  c.To(BL, "F");
  c.Op(D(ADDI, 6, 6, 1));
  c.Op(D(ADDIC_RC, 3, 3, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  c.Label("F");
  c.Op(MFLR | 5 << 21);
  c.To(BL, "G");
  c.Op(D(ADDI, 7, 7, 1));
  c.To(BL, "G");
  c.Op(MTLR | 5 << 21);
  c.Op(BLR);
  c.Label("G");
  c.Op(D(ADDI, 4, 4, 1));
  c.Op(BLR);
  return c;
}
}  // namespace

TEST(JitArm64AotForm, CallsReturn)
{
  const Result image = ExpectAsInterpreted({Calls(20).Words(), {}});
  EXPECT_EQ(image.snapshots.back().gpr[4], 40u);
  EXPECT_EQ(image.interpreted, 0u);
}

// With no event but the last, the dispatcher looks up a block to install it, and no return.
TEST(JitArm64AotForm, ReturnsAreNotLookedUp)
{
  const Result image = RunProgram({.words = Calls(200).Words(), .looks = 1, .every = 15000}, true);
  EXPECT_EQ(image.snapshots.back().gpr[4], 400u);
  EXPECT_LT(image.lookups, 40u);  // 1000 returns and calls
  EXPECT_GT(image.direct, 10u);
}

// A call through CTR is looked up, and its return is not.
TEST(JitArm64AotForm, IndirectCallsReturn)
{
  Code c;
  c.Op(D(ADDI, 3, 0, 200));
  c.Label("loop");
  c.Op(D(ADDIS, 5, 0, 0));
  c.Op(D(ORI, 5, 5, 0));  // F's address, below
  c.Op(0x7ca903a6);       // mtctr r5
  c.Op(0x4e800421);       // bctrl
  c.Op(D(ADDIC_RC, 3, 3, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  c.Label("F");
  c.Op(D(ADDI, 4, 4, 1));
  c.Op(BLR);
  std::vector<u32> words = c.Words();
  words[2] |= c.At("F");
  const Result image = RunProgram({.words = words, .looks = 1, .every = 15000}, true);
  EXPECT_EQ(image.snapshots.back().gpr[4], 200u);
  EXPECT_GT(image.lookups, 200u);
  EXPECT_LT(image.lookups, 240u);
  ExpectAsInterpreted({words, {}});
}

// A callee that returns past its call, and one that returns to its caller's caller.
TEST(JitArm64AotForm, ReturnsElsewhere)
{
  Code c;
  c.Op(D(ADDI, 3, 0, 20));
  c.Label("loop");
  c.To(BL, "past");
  c.Op(D(ADDI, 6, 6, 1));  // jumped over
  c.Op(D(ADDI, 7, 7, 1));
  c.To(BL, "outer");
  c.Op(D(ADDI, 8, 8, 1));
  c.Op(D(ADDIC_RC, 3, 3, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  c.Label("past");
  c.Op(MFLR | 5 << 21);
  c.Op(D(ADDI, 5, 5, 4));
  c.Op(MTLR | 5 << 21);
  c.Op(BLR);
  c.Label("outer");
  c.Op(MFLR | 9 << 21);
  c.To(BL, "inner");
  c.Op(D(ADDI, 10, 10, 1));  // never
  c.Op(BLR);
  c.Label("inner");
  c.Op(MTLR | 9 << 21);
  c.Op(D(ADDI, 4, 4, 1));
  c.Op(BLR);
  const Result image = ExpectAsInterpreted({c.Words(), {}});
  const Snapshot& s = image.snapshots.back();
  EXPECT_EQ(s.gpr[6], 0u);
  EXPECT_EQ(s.gpr[10], 0u);
  EXPECT_EQ(s.gpr[8], 20u);
}

// Calls that never return, many times more than the stack holds: it is emptied when it is full,
// however long the slice is.
TEST(JitArm64AotForm, TheReturnStackIsBounded)
{
  Code c;
  c.Li(3, MMIO_READ);
  c.Label("loop");
  c.To(BL, "F");
  c.Op(BLR);
  c.Label("F");
  c.Op(D(ADDIC_RC, 4, 4, 1));
  c.Op(D(ADDI, 5, 5, 1));
  c.To(BL, "G");
  c.Op(BLR);
  c.Label("G");
  c.Op(D(LWZ, 6, 3, 0));
  c.To(B, "loop");
  const Result image = RunProgram({.words = c.Words(), .looks = 1, .every = 200000}, true);
  constexpr size_t FRAMES = 4096;  // of the C++ that asks
  EXPECT_GT(image.deep_at_read, JitArm64Aot::RETURN_STACK_SIZE / 2);
  EXPECT_LT(image.deep_at_read, JitArm64Aot::RETURN_STACK_SIZE + FRAMES);
  EXPECT_LT(image.deep_at_slice, JitArm64Aot::RETURN_STACK_SIZE + FRAMES);
}

// A recursion deeper than the stack: the returns whose entries went are right all the same.
TEST(JitArm64AotForm, DeepRecursionReturns)
{
  constexpr u32 DEEP = 3 * JitArm64Aot::RETURN_STACK_SIZE / 16;
  Code c;
  c.Li(1, 0x30000);
  c.Op(D(ADDI, 3, 0, DEEP));
  c.To(BL, "F");
  c.Label("end");
  c.To(B, "end");
  c.Label("F");
  c.Op(MFLR);
  c.Op(D(STW, 0, 1, 0));
  c.Op(D(ADDI, 1, 1, 0xfffc));
  c.Op(D(ADDIC_RC, 3, 3, 0xffff));
  c.To(BNE, "deeper");
  c.To(B, "back");
  c.Label("deeper");
  c.To(BL, "F");
  c.Label("back");
  c.Op(D(ADDI, 1, 1, 4));
  c.Op(D(LWZ, 0, 1, 0));
  c.Op(MTLR);
  c.Op(D(ADDI, 4, 4, 1));
  c.Op(BLR);
  const Result image = ExpectAsInterpreted({c.Words(), {}, false, 200, 397});
  EXPECT_EQ(image.snapshots.back().gpr[4], DEEP);
  EXPECT_EQ(image.snapshots.back().gpr[1], 0x30000u);
}

// Blocks that end in a tail in their own way (an idle loop's, an exception's) after accesses whose
// slow paths lie past it, and are taken.
TEST(JitArm64AotForm, SlowPathsPastATail)
{
  Code c;
  c.Li(3, MMIO_READ);
  c.Op(D(ADDI, 4, 0, 20));
  c.Label("loop");
  c.Op(D(LWZ, 5, 3, 0));
  c.Op(X(31, 6, 6, 5, 266));  // add r6, r6, r5
  c.Op(D(LWZ, 5, 3, 0));
  c.Op(X(31, 6, 6, 5, 266));
  c.Op(0x44000002);  // sc: to 0xc00, and back
  c.Op(D(ADDIC_RC, 4, 4, 0xffff));
  c.To(BNE, "loop");
  c.Label("idle");
  c.Op(D(LWZ, 7, 3, 0));
  c.To(B, "idle");
  constexpr u32 RFI = 0x4c000064;
  const Result image = ExpectAsInterpreted({c.Words(), {{0xc00, RFI}}});
  EXPECT_EQ(image.snapshots.back().gpr[6], 40u);
}

// An exit past the last slot of the link table is counted, and the emit writes no image for it.
TEST(JitArm64AotForm, AFullLinkTableIsNoticed)
{
  for (const u32 left : {1u, 64u})
  {
    const Result image =
        RunProgram({.words = Calls(2).Words(), .looks = 1, .links_left = left}, true);
    EXPECT_EQ(image.links_short, left == 1);
  }
}

// Code rewritten under a link that was taken: the link's block is gone, and the branch, which the
// image fixed, is not taken.
TEST(JitArm64AotForm, RewrittenCodeIsNotEntered)
{
  Code c;
  c.Op(D(ADDI, 3, 0, 12));
  c.Li(8, D(ADDI, 4, 4, 0x100));
  c.Li(9, 0);
  c.Label("loop");
  c.Op(D(11, 0, 3, 6));  // cmpwi r3, 6
  c.To(BNE, "skip");
  c.Op(X(31, 8, 0, 9, 151));  // stwx r8, 0, r9
  c.Op(X(31, 0, 0, 9, 54));   // dcbst
  c.Op(X(31, 0, 0, 9, 982));  // icbi
  c.Op(0x4c00012c);           // isync
  c.Label("skip");
  c.Op(D(11, 0, 3, 0x7000));
  c.To(BNE, "target");  // always, and never followed
  c.Label("back");
  c.Op(D(ADDIC_RC, 3, 3, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  c.Label("target");
  c.Op(D(ADDI, 4, 4, 1));
  c.Op(D(ADDI, 5, 5, 1));
  c.To(B, "back");
  std::vector<u32> words = c.Words();
  words[3] = D(ADDIS, 9, 0, c.At("target") >> 16);
  words[4] = D(ORI, 9, 9, c.At("target"));
  const Result image = ExpectAsInterpreted({words, {}});
  EXPECT_EQ(image.snapshots.back().gpr[4], 6 + 6 * 0x100u);
}

namespace
{
// Ops the interpreter runs in the middle of a block, after compiled ones have held what they write:
// a float register for the last time, and registers known as constants, of which lswi writes three.
TEST(JitArm64AotForm, OpsLeftToTheInterpreter)
{
  Code c;
  c.Li(10, DATA + 0x100);
  c.Op(D(ADDI, 20, 0, 5));
  c.Label("loop");
  c.Op(D(LFD, 1, 10, 0));
  c.Op(X(63, 7, 0, 1, 12));      // frsp f7, f1
  c.Op(X(63, 7, 0, 1, 12) | 1);  // frsp. f7, f1
  c.Op(D(ADDI, 15, 0, 1));
  c.Op(D(ADDI, 16, 0, 2));
  c.Op(D(ADDIS, 17, 0, 3));
  c.Op(X(31, 15, 10, 11, 597));  // lswi r15, r10, 11
  c.Op(D(ADDI, 16, 16, 5));
  c.Op(X(31, 18, 17, 15, 266));  // add r18, r17, r15
  c.Op(D(ADDI, 10, 10, 4));
  c.Op(D(ADDIC_RC, 20, 20, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  ExpectAsInterpreted({c.Words(), {}, false, 60, 9});
}

// A wait skipped at an exit whose block is not installed yet: with time left, that block is looked
// up, and no slice is ended early for the flags the skip leaves.
TEST(JitArm64AotForm, ASkippedWaitHasTimeLeft)
{
  constexpr u32 BEQ = 0x41820000, CMPWI = 11;
  Code c;
  c.Li(3, DATA);
  c.Op(D(ADDI, 9, 0, 0));  // `second`'s address, below
  c.Op(0x7d2903a6);        // mtctr r9
  c.Op(0x4e800420);        // bctr: so that `second` starts a block, before there is one of `first`
  c.Label("first");
  c.Op(D(LBZ, 0, 3, 4));
  c.Op(D(CMPWI, 0, 0, 0));
  c.To(BEQ, "second");
  c.Label("done");
  c.Op(D(ADDI, 5, 5, 1));
  c.To(B, "done");
  c.Label("second");
  c.Op(D(LBZ, 0, 3, 8));
  c.Op(D(CMPWI, 0, 0, 0));
  c.To(BEQ, "first");
  c.Op(D(ADDI, 6, 6, 1));
  c.To(B, "first");
  std::vector<u32> words = c.Words();
  words[2] |= c.At("second");
  const Result image = ExpectAsInterpreted({words, {{DATA + 4, 0}, {DATA + 8, 0}}, false, 8, 701});
  EXPECT_LE(image.slices, 9u);  // one a look, and the first
}

// Every kind of access from one register, `at` offsets from it, for a register that goes over the
// edge between two pages 8 bytes a turn. What is read is added up, and stored too.
Code Accesses(bool down, bool update)
{
  constexpr u32 TURNS = 24;
  Code c;
  c.Li(3, LOGICAL + PAGE - 0x80);
  c.Op(D(ADDI, 20, 0, TURNS));
  c.Op(D(ADDI, 28, 0, 0x1234));
  c.Op(D(ADDI, 29, 0, 0x2345));
  c.Op(D(ADDI, 30, 0, 0x3456));
  c.Op(D(ADDI, 31, 0, 0x4567));
  c.Label("loop");
  if (update)
  {
    c.Op(D(ADDI, 3, 3, 0xfff0));
    c.Op(D(LWZU, 21, 3, 0x10));
    c.Op(X(31, 4, 4, 21, 266));  // add r4, r4, r21
  }
  std::vector<u32> ops = {D(LBZ, 5, 3, 0),       D(LWZ, 6, 3, 4),     D(LHZ, 7, 3, 10),
                          D(STW, 20, 3, 12),     D(LFS, 1, 3, 16),    D(STFS, 1, 3, 20),
                          D(LFD, 2, 3, 24),      D(STFD, 2, 3, 32),   PSQ(PSQ_L, 3, 3, 40),
                          PSQ(PSQ_ST, 3, 3, 48), D(STB, 5, 3, 57),    D(STH, 7, 3, 58),
                          D(STMW, 28, 3, 64),    D(LWZ, 8, 3, 0xfff8)};
  if (down)
    std::ranges::reverse(ops);
  for (const u32 op : ops)
    c.Op(op);
  for (const u32 r : {5, 6, 7, 8})
    c.Op(X(31, 4, 4, r, 266));
  c.Op(D(ADDI, 3, 3, 8));
  c.Op(D(ADDIC_RC, 20, 20, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  return c;
}
}  // namespace

// Accesses that share a page lookup, over the edge of their page into one that lies elsewhere.
TEST(JitArm64AotForm, SharedLookupsAtAPagesEdge)
{
  for (const bool down : {false, true})
  {
    for (const bool update : {false, true})
    {
      SCOPED_TRACE(fmt::format("down {}, update {}", down, update));
      const Result image = ExpectAsInterpreted({Accesses(down, update).Words(), {}, true, 200, 17});
      EXPECT_EQ(image.snapshots.back().gpr[20], 0u);
      EXPECT_EQ(image.interpreted, 0u);
      EXPECT_GT(image.through_bases, 10u);
    }
  }
}

// What is mapped where, changed between two accesses that would share a lookup.
TEST(JitArm64AotForm, SharedLookupsEndWithTheMapping)
{
  constexpr u32 MTDBAT0L = 0x7c0003a6 | (SPR_DBAT0L & 31) << 16 | (SPR_DBAT0L >> 5) << 11;
  Code c;
  c.Op(D(ADDI, 20, 0, 6));
  c.Li(3, LOGICAL);
  c.Li(16, PAGES[1] | 2);
  c.Li(17, PAGES[0] | 2);
  c.Label("loop");
  c.Op(D(ADDI, 3, 3, 0x10));
  c.Op(D(LWZ, 4, 3, 0));
  c.Op(D(LWZ, 5, 3, 4));
  c.Op(MTDBAT0L | 16 << 21);
  c.Op(D(LWZ, 6, 3, 0));
  c.Op(D(LWZ, 7, 3, 4));
  c.Op(D(STW, 4, 3, 8));
  c.Op(MTDBAT0L | 17 << 21);
  c.Op(X(31, 8, 8, 6, 266));  // add r8, r8, r6
  c.Op(X(31, 9, 9, 7, 266));
  c.Op(D(ADDIC_RC, 20, 20, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  std::vector<std::pair<u32, u32>> data;
  for (u32 i = 0; i < 0x100; i += 4)
  {
    data.emplace_back(PAGES[0] + i, 0x1000 + i);
    data.emplace_back(PAGES[1] + i, 0x2000000 + i);
  }
  const Result image = ExpectAsInterpreted({c.Words(), data, true, 200, 17});
  EXPECT_EQ(image.snapshots.back().gpr[8] >> 24, 12u);  // six times the other page's
}

// A register written between two accesses from it, by an op of its own and by the access before.
TEST(JitArm64AotForm, SharedLookupsEndWithTheirRegister)
{
  Code c;
  c.Li(3, DATA);
  c.Op(D(LWZ, 4, 3, 0));
  c.Op(D(LWZ, 5, 3, 4));
  c.Op(D(LWZ, 6, 3, 8));
  c.Op(D(ADDI, 3, 3, 0x40));
  c.Op(D(LWZ, 7, 3, 0));
  c.Op(D(LWZ, 8, 3, 4));
  c.Op(D(LWZ, 9, 3, 8));
  c.Op(D(STW, 3, 3, 0x10));
  c.Op(D(LWZ, 3, 3, 0x10));
  c.Op(D(LWZ, 10, 3, 0));
  c.Op(D(LWZ, 11, 3, 0x20));
  c.Op(D(LWZ, 12, 3, 0x24));
  c.Op(D(LWZ, 13, 3, 0x28));
  c.Label("end");
  c.To(B, "end");
  // (r3 a constant would be no register's address: read from memory)
  std::vector<u32> words = c.Words();
  words[1] = D(LWZ, 3, 3, 0x100);
  words[0] = D(ADDIS, 3, 0, DATA >> 16);
  ExpectAsInterpreted({words, {{DATA + 0x100, DATA + 0x20}}});
}

// Multiply-adds whose exact result is a hair off halfway between two singles, where rounding to a
// double lands on the half: the error terms decide, above and below, and in either of a pair.
TEST(JitArm64AotForm, MultiplyAddsRoundTies)
{
  std::vector<std::pair<u32, u32>> data;
  const auto put_double = [&](u32 at, double value) {
    const u64 bits = std::bit_cast<u64>(value);
    data.emplace_back(DATA + at, static_cast<u32>(bits >> 32));
    data.emplace_back(DATA + at + 4, static_cast<u32>(bits));
  };
  const double half = std::ldexp(1.0, -24), hair = std::ldexp(1.0, -60);
  // a, b of a * 1 + b
  const std::array<std::pair<double, double>, 6> doubles = {std::pair{half + hair, 1.0},
                                                            {half - hair, 1.0 + 2 * half},
                                                            {-half - hair, -1.0},
                                                            {-half + hair, -1.0 - 2 * half},
                                                            {half, 1.0},
                                                            {0.3, 1.7}};
  Code c;
  c.Li(3, DATA);
  c.Li(9, DATA + 0x200);
  put_double(0x180, 1.0);
  c.Op(D(LFD, 3, 3, 0x180));
  for (u32 i = 0; i < doubles.size(); i++)
  {
    put_double(16 * i, doubles[i].first);
    put_double(16 * i + 8, doubles[i].second);
    c.Op(D(LFD, 1, 3, 16 * i));
    c.Op(D(LFD, 2, 3, 16 * i + 8));
    // fmadds, fmsubs, fnmadds, fnmsubs
    for (u32 k = 0; k < 4; k++)
    {
      c.Op(A(59, 4, 1, 3, 2, std::array<u32, 4>{29, 28, 31, 30}[k]));
      c.Op(D(STFD, 4, 9, 32 * i + 8 * k));
    }
  }
  // the same for pairs of doubles (a pair of singles is multiplied and added as singles, exactly
  // once rounded): the tie in the first of the pair, then in the second
  for (const u32 swapped : {0, 1})
  {
    for (u32 k = 0; k < 4; k++)
    {
      const u32 tie = 16 * k, plain = 16 * 5;
      const u32 first = swapped ? plain : tie, second = swapped ? tie : plain;
      for (u32 v = 0; v < 2; v++)
      {
        c.Op(D(LFD, 5, 3, first + 8 * v));
        c.Op(D(LFD, 6, 3, second + 8 * v));
        c.Op(X(4, 7 + v, 5, 6, 528));  // ps_merge00
      }
      c.Op(X(4, 9, 3, 3, 528));
      for (u32 n = 0; n < 4; n++)
      {
        c.Op(A(4, 10, 7, 9, 8, std::array<u32, 4>{29, 28, 31, 30}[n]));
        c.Op(PSQ(PSQ_ST, 10, 9, 0x100 + 128 * swapped + 32 * k + 8 * n));
      }
    }
  }
  c.Label("end");
  c.To(B, "end");
  const Result image = ExpectAsInterpreted({c.Words(), data});
  // and the ties went as they should
  const std::vector<u8>& out = image.snapshots.back().data;
  const auto stored = [&](u32 at) {
    u64 bits = 0;
    for (u32 i = 0; i < 8; i++)
      bits = bits << 8 | out[0x200 + at + i];
    return std::bit_cast<double>(bits);
  };
  EXPECT_EQ(stored(0), 1.0 + 2 * half);
  EXPECT_EQ(stored(32), 1.0 + 2 * half);
}
