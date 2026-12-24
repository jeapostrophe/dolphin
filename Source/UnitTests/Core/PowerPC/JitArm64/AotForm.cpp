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
#include <fstream>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Common/ChunkFile.h"
#include "Common/CommonTypes.h"
#include "Common/FileUtil.h"
#include "Core/Config/MainSettings.h"
#include "Core/CoreTiming.h"
#include "Core/HW/GPFifo.h"
#include "Core/HW/MMIO.h"
#include "Core/HW/Memmap.h"
#include "Core/HW/ProcessorInterface.h"
#include "Core/HW/SystemTimers.h"
// (before gtest, whose TEST is a function of Dolphin's emitters)
#include "AotImage.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"
#include "VideoCommon/Fifo.h"

#include <fmt/format.h>
#include <gtest/gtest.h>

namespace
{
constexpr u32 MAIN = 0x3000;
constexpr u32 DATA = 0x10000;
// No device's registers: a read notes how deep the stack is, a write changes DATA's last word
constexpr u32 MMIO_READ = 0x0C003F04, MMIO_WRITE = 0x0C003F08;
// and one that reads as the time and, written, ends the timing slice
constexpr u32 MMIO_TIME = 0x0C003F0C;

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
  // The address of a place named later
  void LiAt(u32 rd, const std::string& name, u32 high = 0)
  {
    m_addresses.push_back({m_words.size(), name, high});
    Li(rd, 0);
  }
  // `word` put at `name` by the program, translated (DBAT2) or not: r7 to r9 are its own
  void Rewrite(const std::string& name, u32 word, bool translated)
  {
    Li(8, word);
    LiAt(9, name, translated ? 0xC000 : 0);
    LiAt(7, name);
    Op(X(31, 8, 0, 9, 151));  // stwx r8, 0, r9
    Op(X(31, 0, 0, 9, 54));   // dcbst
    Op(X(31, 0, 0, 7, 982));  // icbi, of the address it is fetched at
    Op(0x4c00012c);           // isync
  }
  std::vector<u32> Words() const
  {
    std::vector<u32> words = m_words;
    for (const auto& [i, name, high] : m_addresses)
    {
      words[i] |= high | m_labels.at(name) >> 16;
      words[i + 1] |= m_labels.at(name) & 0xffff;
    }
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
  std::vector<std::tuple<size_t, std::string, u32>> m_addresses;
  std::unordered_map<std::string, u32> m_labels;
};
constexpr u32 B = 0x48000000, BL = 0x48000001, BNE = 0x40820000;

struct Program
{
  std::vector<u32> words;
  std::vector<std::pair<u32, u32>> data;  // physical address, word
  bool translated = false;                // data addresses go through the BATs below
  u32 looks = 400, every = 7;
  std::vector<u32> order;  // the image's first blocks, by address
  std::string log;         // the file its blocks are listed in as it runs
  u64 log_period = 0, log_window = 0;
  u32 links_left = 0;  // an image only made: with that many slots of the link table free
};

struct Snapshot
{
  u32 pc, lr, ctr, cr, ca, fpscr;
  std::array<u32, 32> gpr;
  std::array<u64, 64> ps;
  std::vector<u8> data;
  std::vector<u8> pipe;  // the gather pipe's bytes, and where the next 32 of them go
  bool operator==(const Snapshot&) const = default;
};

struct Result
{
  std::vector<Snapshot> snapshots;
  u64 installs = 0, interpreted = 0;
  bool links_short = false;
  size_t direct = 0, through_bases = 0;
  std::vector<u32> laid;  // the image's blocks, by where their code is
  // the dispatcher's lookups and timing slices, in the image's run
  u32 lookups = 0, slices = 0;
  u32 slow_stores = 0;                         // made in C++, in the image's run
  size_t deep_at_read = 0, deep_at_slice = 0;  // the most stack below enter_code's, in bytes
};

// DATA's pages by both: see Boot
constexpr std::array<u32, 2> PAGES = {0x40000, 0x80000};
constexpr u32 PAGE = 0x20000, LOGICAL = 0x80000000;
// The gather pipe, for the guest, and the RAM it fills
constexpr u32 PIPE = 0xCC008000, PIPE_TO = 0x20000, PIPE_SIZE = 0x400;

std::vector<Snapshot> s_snapshots;
u32 s_lookups, s_slices, s_slow_stores;
size_t s_deep_at_read, s_deep_at_slice;

void Look(Core::System& system, u64 last, s64)
{
  auto& ppc = system.GetPPCState();
  // The float status as it would be read now, which leaves it as unread as it was
  const auto left = std::pair(ppc.aot_fprf_kind, ppc.aot_fprf_compare);
  const u32 before = ppc.fpscr.Hex;
  PowerPC::SettleFPRF(ppc);
  const u32 fpscr = ppc.fpscr.Hex & ~0x800u;
  ppc.fpscr.Hex = before;
  std::tie(ppc.aot_fprf_kind, ppc.aot_fprf_compare) = left;
  Snapshot s{ppc.pc, ppc.spr[SPR_LR], ppc.spr[SPR_CTR], ppc.cr.Get(), ppc.xer_ca, fpscr, {}, {}, {},
             {}};
  std::copy_n(ppc.gpr, 32, s.gpr.begin());
  for (u32 i = 0; i < 64; i++)
    s.ps[i] = i % 2 ? ppc.ps[i / 2].PS1AsU64() : ppc.ps[i / 2].PS0AsU64();
  const u8* const ram = system.GetMemory().GetRAM();
  s.data.insert(s.data.end(), ram + DATA, ram + DATA + 0x400);
  // the end of the one page and the start of the other, and what lies past the first in RAM
  s.data.insert(s.data.end(), ram + PAGES[0] + PAGE - 0x100, ram + PAGES[0] + PAGE + 0x100);
  s.data.insert(s.data.end(), ram + PAGES[1] - 0x100, ram + PAGES[1] + 0x100);
  s.pipe.assign(ppc.gather_pipe_base_ptr, ppc.gather_pipe_ptr);
  const u32 to = system.GetProcessorInterface().m_fifo_cpu_write_pointer;
  s.pipe.push_back(static_cast<u8>(to - PIPE_TO >> 5));
  s.data.insert(s.data.end(), ram + PIPE_TO, ram + PIPE_TO + PIPE_SIZE);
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

template <typename T>
void CountedStore(PowerPC::MMU& mmu, Common::MakeAtLeastU32<T> value, u32 address)
{
  s_slow_stores++;
  PowerPC::WriteFromJit<T>(mmu, value, address);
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
  memory.GetMMIOMapping()->Register(
      MMIO_WRITE, MMIO::InvalidRead<u32>(),
      MMIO::ComplexWrite<u32>([](Core::System& s, u32, u32 value) {
        s.GetMemory().Write_U32(s.GetMemory().Read_U32(DATA + 0x3fc) * 3 + value, DATA + 0x3fc);
      }));
  memory.GetMMIOMapping()->Register(MMIO_TIME, MMIO::ComplexRead<u32>([](Core::System& s, u32) {
                                      return static_cast<u32>(s.GetCoreTiming().GetTicks());
                                    }),
                                    MMIO::ComplexWrite<u32>([](Core::System& s, u32, u32) {
                                      s.GetCoreTiming().ForceExceptionCheck(0);
                                    }));
  auto& ppc = system.GetPPCState();
  // Two pages that lie together for the guest, LOGICAL and the next, and apart in RAM
  for (u32 i = 0; i < 2; i++)
  {
    ppc.spr[SPR_DBAT0U + 2 * i] = (LOGICAL + i * PAGE) | 3;
    ppc.spr[SPR_DBAT0L + 2 * i] = PAGES[i] | 2;
  }
  // Physical memory from its start, uncached: the devices, and RAM again
  ppc.spr[SPR_DBAT2U] = 0xC0001FFF;
  ppc.spr[SPR_DBAT2L] = 0x2A;
  system.GetMMU().DBATUpdated();
  system.GetGPFifo().Init();
  system.GetFifo().Prepare();
  auto& pi = system.GetProcessorInterface();
  pi.m_fifo_cpu_base = pi.m_fifo_cpu_write_pointer = PIPE_TO;
  pi.m_fifo_cpu_end = PIPE_TO + PIPE_SIZE - GPFifo::GATHER_PIPE_SIZE;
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
    std::vector<u64> order;
    for (const u32 at : p.order)
      order.push_back(JitArm64Aot::AotKey(at, ppc.feature_flags));
    if (!p.log.empty())
      jit.LogBlocks(p.log, p.log_period, p.log_window);
    jit.StartImage({{MAIN, static_cast<u32>(p.words.size()), p.words.data()}}, order);
    std::vector<JitArm64Aot::DiscBlock> blocks = jit.Image().blocks;
    std::ranges::sort(blocks, {}, &JitArm64Aot::DiscBlock::code);
    for (const auto& block : blocks)
      result.laid.push_back(block.ea);
    // Each lookup counted: the routines' own table finds nothing, and what they call counts
    static const std::vector<const void*> NO_BLOCKS(
        JitBaseBlockCache::FAST_BLOCK_MAP_FALLBACK_ELEMENTS);
    jit.ReplaceImport("fast_block_map_fallback", NO_BLOCKS.data());
    jit.ReplaceImport("JitBase::Dispatch", reinterpret_cast<const void*>(&CountedDispatch));
    jit.ReplaceImport("CoreTiming::GlobalAdvance", reinterpret_cast<const void*>(&CountedAdvance));
    const auto count_stores = [&jit]<typename T>(std::type_identity<T>, const char* name) {
      jit.ReplaceImport(name, reinterpret_cast<const void*>(&CountedStore<T>));
    };
    count_stores(std::type_identity<u8>{}, "PowerPC::WriteFromJit<u8>");
    count_stores(std::type_identity<u16>{}, "PowerPC::WriteFromJit<u16>");
    count_stores(std::type_identity<u32>{}, "PowerPC::WriteFromJit<u32>");
    count_stores(std::type_identity<u64>{}, "PowerPC::WriteFromJit<u64>");
    result.direct = jit.Image().direct;
    result.through_bases = jit.Aot().stats.through_bases;
  }

  ppc.pc = ppc.npc = MAIN;
  s_snapshots.clear();
  s_lookups = s_slices = s_slow_stores = 0;
  s_deep_at_read = s_deep_at_slice = 0;
  auto* look = timing.RegisterEvent("look", Look);
  ppc.downcount = 0;
  timing.Advance();
  system.GetSystemTimers().TimeBaseSet();  // (or the time base is of the test before)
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
  result.slow_stores = s_slow_stores;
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
    if (a.pipe != b.pipe)
      what += fmt::format("; {} bytes in the gather pipe, {}, or not the same", a.pipe.size() - 1,
                          b.pipe.size() - 1);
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

// The guest registers that stay in the host's, r0, r3 to r5 and CR0: constants left in them where a
// block ends, on both sides of a branch; ops the interpreter runs that read and write them; and a
// block that is not as the image has it, which changes them.
TEST(JitArm64AotForm, TheKeptRegistersAreSeenOutsideTheCode)
{
  constexpr u32 CMPWI = 11, LSWI = 597, STSWI = 725;
  Code c;
  c.Li(10, LOGICAL + 0x100);
  c.Li(13, LOGICAL + 0x180);
  c.Op(D(ADDI, 20, 0, 40));
  c.Rewrite("target", D(ADDI, 4, 4, 0x100), true);
  c.Label("loop");
  c.Op(D(ADDI, 0, 0, 0x1234));
  c.Op(D(ADDI, 3, 0, 0));
  c.Op(D(ADDIS, 5, 0, 0x7654));
  c.Op(D(CMPWI, 0, 20, 20));
  c.To(BNE, "on");
  c.Op(D(ADDI, 3, 0, 7));
  c.Label("on");
  c.Op(X(31, 11, 5, 0, 266));  // add r11, r5, r0
  c.Op(D(STW, 3, 10, 0));
  c.Op(D(STW, 11, 10, 4));
  c.Op(X(31, 3, 10, 11, LSWI));  // lswi r3, r10, 11: by the interpreter
  c.Op(X(31, 12, 12, 4, 266));   // add r12, r12, r4
  c.Op(D(ADDI, 5, 5, 0x55));
  c.Op(X(31, 3, 13, 12, STSWI));  // stswi r3, r13, 12
  c.Op(D(ADDI, 4, 20, 3));
  c.Op(D(CMPWI, 0, 20, 0x7000));
  c.To(BNE, "target");  // always, and never followed
  c.Label("back");
  c.To(0x41810000, "more");  // bgt
  c.Op(D(ADDI, 14, 14, 1));
  c.Label("more");
  c.Op(X(31, 15, 15, 4, 266));
  c.Op(D(ADDIC_RC, 20, 20, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  c.Label("target");
  c.Op(D(ADDI, 4, 4, 1));
  c.Op(D(ADDI, 0, 3, 5));
  c.Op(D(CMPWI, 0, 4, 0x110));
  c.To(B, "back");
  const Result image = ExpectAsInterpreted({c.Words(), {}, true, 900, 13});
  EXPECT_GT(image.interpreted, 30u);
}

// More guest registers in a block than the host has, those that are kept the longest unused.
TEST(JitArm64AotForm, ABlockOfEveryRegister)
{
  Code c;
  c.Li(3, DATA + 0x100);
  c.Op(D(ADDI, 0, 0, 0x77));
  c.Op(D(ADDI, 4, 0, 0x44));
  c.Op(D(ADDI, 5, 0, 0x55));
  c.Op(D(ADDI, 2, 0, 9));
  c.Label("loop");
  c.Op(X(31, 1, 3, 4, 266));  // add r1, r3, r4
  c.Op(X(31, 6, 0, 5, 266));
  c.Op(D(11, 0, 1, 0));  // cmpwi r1, 0
  for (u32 r = 7; r < 32; r++)
    c.Op(X(31, r, r - 1, r - 2 == 5 ? 6 : r - 2, 266));
  c.Op(D(STW, 31, 3, 0));
  for (u32 r = 31; r > 7; r--)
    c.Op(X(31, r - 1, r, r - 1, 266));
  c.Op(D(STW, 7, 3, 4));
  c.Op(D(LWZU, 8, 3, 4));
  c.Op(X(31, 4, 4, 8, 266));
  c.Op(X(31, 5, 5, 0, 266));
  c.Op(X(31, 0, 0, 30, 266));
  c.To(0x41820000, "end");  // beq
  c.Op(D(ADDIC_RC, 2, 2, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  ExpectAsInterpreted({c.Words(), {}, false, 60, 41});
}

// The time as a device and the time base have it inside a block, a slice a device ends, and the
// loop of dcbf that takes the cycles of many turns at once.
TEST(JitArm64AotForm, TheCycleCountIsSeenOutsideTheCode)
{
  constexpr u32 MFTB = 0x7c0c42e6, MTCTR = 0x7c0903a6, BDNZ = 0x42000000;
  Code c;
  c.Li(3, 0xC0000000 | MMIO_TIME);
  c.Li(9, LOGICAL + 0x100);
  c.Op(D(ADDI, 20, 0, 60));
  c.Label("loop");
  c.Op(D(LWZ, 4, 3, 0));
  c.Op(D(ADDI, 5, 5, 1));
  c.To(B, "next");
  c.Label("next");
  c.Op(D(ADDI, 6, 6, 2));
  c.Op(D(LWZ, 7, 3, 0));
  c.Op(MFTB | 8 << 21);
  c.Op(X(31, 10, 10, 7, 266));  // add r10, r10, r7
  c.Op(D(11, 0, 20, 30));       // cmpwi r20, 30
  c.To(BNE, "on");
  c.Op(D(STW, 4, 3, 0));  // ends the slice, once
  c.Op(D(ADDI, 11, 11, 1));
  c.Label("on");
  c.Op(D(ADDI, 12, 0, 40));
  c.Op(MTCTR | 12 << 21);
  c.Op(D(ADDI, 13, 9, 0));
  c.Label("flush");
  c.Op(X(31, 0, 0, 13, 86));  // dcbf 0, r13
  c.Op(D(ADDI, 13, 13, 32));
  c.To(BDNZ, "flush");
  c.Op(MFTB | 16 << 21);  // long after the last call of C++
  c.Op(D(LWZ, 14, 3, 0));
  c.Op(D(ADDIC_RC, 20, 20, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  const Result image = ExpectAsInterpreted({c.Words(), {}, true, 900, 23});
  EXPECT_EQ(image.snapshots.back().gpr[11], 1u);
}

// A list of blocks to lay first, one of them twice and one that is no block's, moves their code and
// nothing else.
TEST(JitArm64AotForm, AnOrderMovesCodeAlone)
{
  const Code c = Calls(20);
  const Result as_added = ExpectAsInterpreted({c.Words(), {}});
  Program p{c.Words(), {}};
  p.order = {c.At("G"), 0x100, c.At("F"), c.At("G"), MAIN};
  const Result image = ExpectAsInterpreted(p);
  EXPECT_EQ(image.snapshots, as_added.snapshots);
  EXPECT_EQ(image.direct, as_added.direct);
  ASSERT_EQ(image.laid.size(), as_added.laid.size());
  std::vector<u32> rest = as_added.laid;
  std::erase_if(rest, [&](u32 at) { return std::ranges::count(p.order, at) != 0; });
  std::vector<u32> want = {c.At("G"), c.At("F"), MAIN};
  want.insert(want.end(), rest.begin(), rest.end());
  EXPECT_EQ(image.laid, want);
}

// A run lists its blocks as they are first reached, without a difference to it.
TEST(JitArm64AotForm, ARunListsItsBlocks)
{
  const std::string dir = File::CreateTempDir();
  const Code c = Calls(20);
  Program p{c.Words(), {}};
  p.log = dir + "/blocks";
  p.log_period = p.log_window = 1'000'000;
  const Result image = ExpectAsInterpreted(p);
  std::ifstream file(p.log);
  std::string mark;
  file >> mark;
  EXPECT_EQ(mark, "-");
  std::vector<u32> listed;
  for (u64 key; file >> std::hex >> key;)
    listed.push_back(static_cast<u32>(key));
  EXPECT_TRUE(file.eof());
  // each block that was installed, once, and the one the run began with first
  EXPECT_EQ(listed.size(), image.installs);
  ASSERT_GE(listed.size(), 3u);
  EXPECT_EQ(listed.front(), MAIN);
  for (const u32 at : listed)
  {
    EXPECT_EQ(std::ranges::count(listed, at), 1);
    EXPECT_EQ(std::ranges::count(image.laid, at), 1);
  }
  File::DeleteDirRecursively(dir);
}

// Every so often the blocks are taken out, and those that run then are listed again: the loop's
// here, and never those before it.
TEST(JitArm64AotForm, ARunListsItsBlocksAgain)
{
  const std::string dir = File::CreateTempDir();
  Code c;
  c.Op(D(ADDI, 3, 0, 0x7000));
  c.LiAt(20, "other");
  c.To(B, "loop");
  c.Label("loop");
  c.Op(D(ADDI, 5, 5, 3));
  c.Op(D(11, 0, 3, 0x7001));  // cmpwi
  c.To(BNE, "other");         // always, and never followed
  c.Label("back");
  c.Op(D(ADDIC_RC, 3, 3, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  for (u32 k = 0; k < 8; k++)
    c.Op(0x60000000);  // (so that `other` is in a cache line of its own)
  c.Label("other");
  c.Op(D(ADDI, 6, 6, 1));
  c.Op(X(31, 0, 0, 20, 982));  // icbi of itself: so that a block is installed at every turn
  c.To(B, "back");
  Program p{c.Words(), {}};
  p.log = dir + "/blocks";
  p.log_period = 5000;
  p.log_window = 1000;
  p.looks = 300;
  p.every = 97;
  ExpectAsInterpreted(p);
  std::ifstream file(p.log);
  std::vector<std::vector<u32>> windows;
  for (std::string line; file >> line;)
  {
    if (line == "-")
      windows.emplace_back();
    else
      windows.back().push_back(static_cast<u32>(std::stoull(line, nullptr, 16)));
  }
  ASSERT_GT(windows.size(), 3u);
  EXPECT_EQ(windows[0].front(), MAIN);
  for (size_t i = 1; i < windows.size(); i++)
  {
    EXPECT_FALSE(windows[i].empty());
    EXPECT_EQ(std::ranges::count(windows[i], MAIN), 0);
    EXPECT_EQ(std::ranges::count(windows[i], c.At("loop")), 1);
  }
  File::DeleteDirRecursively(dir);
}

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

// Results of every class, single, double and paired, and compares after them, with every op that
// names FPSCR between.
TEST(JitArm64AotForm, TheFloatStatusIsThereWhenLookedAt)
{
  constexpr u32 MFFS = 0xfc00048e;
  const std::vector<u64> doubles = {0x3ff8000000000000, 0xbff8000000000000, 0,
                                    0x8000000000000000, 0x7ff0000000000000, 0xfff0000000000000,
                                    0x7ff8000000000001, 0x0000000000001234, 0x8000000000001234,
                                    0x3810000000000000,  // a denormal as a single
                                    0xb7f0000000000000};
  std::vector<std::pair<u32, u32>> data;
  for (u32 i = 0; i < doubles.size(); i++)
  {
    data.emplace_back(DATA + 0x100 + 8 * i, static_cast<u32>(doubles[i] >> 32));
    data.emplace_back(DATA + 0x104 + 8 * i, static_cast<u32>(doubles[i]));
  }
  Code c;
  c.Li(3, DATA + 0x100);
  c.Li(4, DATA + 0x300);
  c.Op(D(ADDI, 20, 0, static_cast<u32>(doubles.size())));
  c.Op(D(LFD, 0, 3, 0));  // 1.5
  const auto save = [&](u32 at) {
    c.Op(MFFS | 9 << 21);
    c.Op(D(STFD, 9, 4, at));
  };
  c.Label("loop");
  c.Op(D(LFD, 1, 3, 0));
  c.Op(A(63, 2, 1, 0, 0, 25));  // fmul f2, f1, f0
  c.To(B, "next");              // (so that the block ends on it)
  c.Label("next");
  save(0x00);
  c.Op(A(59, 3, 1, 0, 0, 25));  // fmuls f3, f1, f0
  c.To(B, "compare");
  c.Label("compare");
  c.Op(X(63, 1 << 2, 1, 0, 0));  // fcmpu cr1, f1, f0: the class bit is still the product's
  save(0x08);
  c.Op(X(63, 2 << 2, 0, 1, 32));  // fcmpo cr2, f0, f1
  c.To(B, "sum");
  c.Label("sum");
  c.Op(X(4, 4, 1, 1, 21));           // ps_add f4, f1, f1
  c.Op(X(4, 5, 4, 0, 11) | 1 << 6);  // ps_sum1 f5, f4, f1, f0
  c.To(B, "bits");
  c.Label("bits");
  save(0x20);
  c.Op(0xfc00004c | 17 << 21);  // mtfsb1 17
  c.Op(A(63, 6, 1, 0, 1, 21));  // fadd f6, f1, f1
  c.To(B, "more");
  c.Label("more");
  c.Op(0xfc00008c | 16 << 21);  // mtfsb0 16
  save(0x10);
  c.Op(A(63, 6, 1, 0, 1, 20));           // fsub f6, f1, f1
  c.Op(0xfc00010c | 4 << 23 | 5 << 12);  // mtfsfi cr4, 5
  save(0x18);
  c.Op(X(63, 7, 0, 1, 12));                 // frsp f7, f1
  c.Op(0xfc000080 | 5 << 23 | 4 << 18);     // mcrfs cr5, cr4
  c.Op(X(63, 8, 0, 1, 14));                 // fctiw f8, f1
  c.Op(0xfc00058e | 0x08 << 17 | 0 << 11);  // mtfsf 0x08, f0
  c.Op(X(63, 7, 0, 1, 12) | 1);             // frsp. f7, f1: by the interpreter
  c.Op(X(63, 3 << 2, 1, 0, 0));             // fcmpu cr3, f1, f0
  c.Op(D(ADDI, 3, 3, 8));
  c.Op(D(ADDI, 4, 4, 4));
  c.Op(D(ADDIC_RC, 20, 20, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  ExpectAsInterpreted({c.Words(), data, false, 900, 3});
}

// The same left to a block that is not as the image has it, which the Cached Interpreter runs: a
// compare and an mffs there are of the result before them.
TEST(JitArm64AotForm, AMissedBlockSettlesTheFloatStatus)
{
  Code c;
  c.Op(D(ADDI, 3, 0, 12));
  c.Li(10, DATA + 0x100);
  c.Op(D(LFD, 1, 10, 0));
  c.Rewrite("target", D(ADDI, 4, 4, 0x100), false);
  c.Label("loop");
  c.Op(A(63, 2, 1, 0, 1, 21));  // fadd f2, f1, f1: of a class with the bit a compare leaves
  c.Op(D(11, 0, 3, 0x7000));
  c.To(BNE, "target");  // always, and never followed
  c.Label("back");
  c.Op(D(ADDIC_RC, 3, 3, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  c.Label("target");
  c.Op(D(ADDI, 4, 4, 1));
  c.Op(X(63, 1 << 2, 1, 1, 0));  // fcmpu cr1, f1, f1
  c.Op(0xfc00048e | 9 << 21);    // mffs f9
  c.Op(D(STFD, 9, 10, 8));
  c.To(B, "back");
  const Result image =
      ExpectAsInterpreted({c.Words(), {{DATA + 0x100, 0x80000000}, {DATA + 0x104, 0}}});
  EXPECT_GT(image.interpreted, 10u);
}

// The same left to a saved state, and what is worked out.
TEST(JitArm64AotForm, TheFloatStatusIsLeftToNobodyElse)
{
  Machine machine;
  auto& ppc = machine.system.GetPPCState();
  const auto leave = [&ppc](double result, u8 compare) {
    ppc.fpscr.Hex = 0x4;
    ppc.aot_fprf_result = std::bit_cast<u64>(result);
    ppc.aot_fprf_kind = PowerPC::PowerPCState::FPRF_OF_DOUBLE;
    ppc.aot_fprf_compare = compare;
  };
  leave(-0.0, 0);
  std::vector<u8> saved(16 << 20);
  u8* at = saved.data();
  PointerWrap write(&at, saved.size(), PointerWrap::Mode::Write);
  machine.system.GetPowerPC().DoState(write);
  ASSERT_TRUE(write.IsWriteMode());
  EXPECT_EQ(ppc.fpscr.Hex, 0x12004u);
  // what is unread when a state is loaded is not that state's
  leave(1.0, 0);
  at = saved.data();
  PointerWrap read(&at, saved.size(), PointerWrap::Mode::Read);
  machine.system.GetPowerPC().DoState(read);
  PowerPC::SettleFPRF(ppc);
  EXPECT_EQ(ppc.fpscr.Hex, 0x12004u);
  leave(-0.0, PowerPC::PowerPCState::FPRF_COMPARED | PowerPC::CR_GT);
  PowerPC::SettleFPRF(ppc);
  EXPECT_EQ(ppc.fpscr.Hex, 0x14004u);
  PowerPC::SettleFPRF(ppc);
  EXPECT_EQ(ppc.fpscr.Hex, 0x14004u);
}

// Stores of every width to the gather pipe, in an order that fills it at each of its places, and
// at addresses that are the pipe's too but not its first.
TEST(JitArm64AotForm, StoresToTheGatherPipe)
{
  constexpr u32 TURNS = 40, STORES = 18;
  Code c;
  c.Li(3, PIPE);
  c.Li(4, 0x01234567);
  c.Li(9, LOGICAL + 0x100);
  c.Li(10, 0xC0000000 | MMIO_WRITE);
  c.Op(D(LFD, 1, 9, 0));
  c.Op(D(LFS, 2, 9, 8));
  c.Op(PSQ(PSQ_L, 3, 9, 16));
  c.Op(D(ADDI, 20, 0, TURNS));
  c.Label("loop");
  c.Op(D(STB, 4, 3, 0));
  c.Op(D(STW, 4, 3, 0));
  c.Op(D(STH, 4, 3, 0));
  c.Op(D(STFS, 2, 3, 0));
  c.Op(D(STFD, 1, 3, 0));
  c.Op(PSQ(PSQ_ST, 3, 3, 0));
  c.Op(D(ADDI, 4, 4, 0x1111));
  c.Op(D(STW, 4, 3, 0));
  c.Op(D(STW, 4, 3, 4));
  c.Op(D(STH, 4, 3, 0x20));
  c.Op(X(31, 4, 0, 3, 662));  // stwbrx r4, 0, r3
  c.Op(D(STFS, 2, 3, 0));
  c.Op(D(STFS, 2, 3, 0));
  c.Op(D(STW, 20, 3, 0));
  c.Op(D(STFD, 1, 3, 0));
  c.Op(D(STB, 20, 3, 0));
  c.Op(D(STW, 4, 9, 0x40));
  c.Op(D(STW, 4, 10, 0));  // to another device
  c.Op(D(STH, 20, 3, 0));
  c.Op(D(STB, 4, 3, 0));  // (a turn's bytes are 65, so that each store meets every fill)
  c.Op(D(ADDIC_RC, 20, 20, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  const Result image = ExpectAsInterpreted({c.Words(),
                                            {{PAGES[0] + 0x100, 0x3ff12345},
                                             {PAGES[0] + 0x104, 0x6789abcd},
                                             {PAGES[0] + 0x108, 0x40490fdb},
                                             {PAGES[0] + 0x110, 0xc1200000},
                                             {PAGES[0] + 0x114, 0x3e99999a}},
                                            true,
                                            1200,
                                            3});
  // Of a turn's 18, two or three fill the pipe, and three are not to its first address
  EXPECT_GT(image.slow_stores, 3 * TURNS);
  EXPECT_LT(image.slow_stores, TURNS * STORES * 2 / 5);
}

// The pipe's address given to RAM, and back, between two stores.
TEST(JitArm64AotForm, TheGatherPipeMovesWithTheMapping)
{
  constexpr u32 MTDBAT2L = 0x7c0003a6 | (SPR_DBAT2L & 31) << 16 | (SPR_DBAT2L >> 5) << 11;
  constexpr u32 MTDBAT2U = 0x7c0003a6 | (SPR_DBAT2U & 31) << 16 | (SPR_DBAT2U >> 5) << 11;
  Code c;
  c.Op(D(ADDI, 20, 0, 9));
  c.Li(3, PIPE);
  c.Li(16, 0xCC000003);  // 128 KB, of RAM's mirror past its end: not plain RAM
  c.Li(17, 0x04000002);
  c.Li(18, 0xC0001FFF);
  c.Li(19, 0x2A);
  c.Label("loop");
  c.Op(D(STW, 20, 3, 0));
  c.Op(MTDBAT2U | 16 << 21);
  c.Op(MTDBAT2L | 17 << 21);
  c.Op(D(STW, 20, 3, 0));
  c.Op(D(LWZ, 6, 3, 0));
  c.Op(MTDBAT2U | 18 << 21);
  c.Op(MTDBAT2L | 19 << 21);
  c.Op(D(STW, 6, 3, 0));
  c.Op(X(31, 8, 8, 6, 266));  // add r8, r8, r6
  c.Op(D(ADDIC_RC, 20, 20, 0xffff));
  c.To(BNE, "loop");
  c.Label("end");
  c.To(B, "end");
  const Result image = ExpectAsInterpreted({c.Words(), {}, true, 200, 11});
  EXPECT_EQ(image.snapshots.back().gpr[8], 45u);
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
