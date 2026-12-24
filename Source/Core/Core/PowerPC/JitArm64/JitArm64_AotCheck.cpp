// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// JitArm64's AOT check (retro-trainer PLAN RT-132; cores/AOT-DESIGN.md, "Proof"): each block of an
// image made from the disc, run once by the image and once by the Cached Interpreter as it runs an
// image's misses, from the same made-up registers and memory. It is the only check of code nobody
// has played. The registers, the memory written, what is written to devices, the cycles charged and
// the next address must agree. A module's blocks are run with it loaded at each of two bases.
//
// A trial. Memory is filled once with words that are mostly pointers into it, so a block that
// follows pointers stays in memory; the code files are where the game has them. The registers are
// drawn from the trial's seed. A block is run alone (TRIALS): the downcount is 0, so its own timing
// check ends it. And it is run on into the blocks after it (RUNS), LR and CTR being addresses of
// the game's code, until a slice of cycles is spent: that is what crosses the links, the
// dispatcher and the skipped waits. What the interpreter writes goes through the MMU, which lists
// it; the block writes RAM itself, so it is compared where the interpreter wrote, and all of memory
// is compared with its first contents every SWEEP_EVERY trials, which is what finds a write the
// interpreter did not make (or its own next write there, whichever is first). A device's register
// is read as a function of its address, and the reads and writes are compared in order.
//
// Left out, each counted. A trial in which the interpreter raises an alignment exception, which
// JitArm64 never does, and one whose first difference is a denormal single that one side has as 0
// (JitArm64 flushes some the interpreter keeps, and the other way about: JitArm64_Aot.h) or is
// between two NaNs (Config::MAIN_ACCURATE_NANS is off); another is drawn. A run that
// leaves the image's code before its slice is spent is run again to end before it does, and is left
// out where that is no more than its first block. A block holding an op whose effect outlives the
// trial (Outlives).

#include "Core/PowerPC/JitArm64/JitArm64_Aot.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/ranges.h>

#include "Common/MsgHandler.h"
#include "Common/Swap.h"
#include "Core/CoreTiming.h"
#include "Core/HW/CPU.h"
#include "Core/HW/Memmap.h"
#include "Core/PowerPC/CachedInterpreter/CachedInterpreter.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PPCTables.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"

using namespace JitArm64Aot;

namespace
{
constexpr u32 TRIALS = 4, MOST_TRIALS = 64;
constexpr u32 RUNS = 3, MOST_RUNS = 12, LONG_SLICE = 400;
constexpr u32 SWEEP_EVERY = 4096;
constexpr u32 SCRATCH = 0x90100000, SCRATCH_SIZE = 0x200000;
constexpr size_t STATE_SIZE = offsetof(PowerPC::PowerPCState, aot_imports);

struct Random
{
  u64 state;
  u32 operator()()
  {
    state = state * 0x5851f42d4c957f2dULL + 0x14057b7ef767814fULL;
    return static_cast<u32>(state >> 33) ^ static_cast<u32>(state >> 12);
  }
  u32 Below(u32 n) { return (*this)() % n; }
};

u32 Pointer(Random& r)
{
  return SCRATCH + (r.Below(SCRATCH_SIZE) & ~(r.Below(8) ? 7u : 3u));
}

// A word a game's memory or register might hold
u32 AnyWord(Random& r)
{
  constexpr std::array<float, 8> FLOATS = {0.f, 1.f, -1.f, 0.5f, 3.14159f, -250.25f, 1e6f, 1e-4f};
  switch (r.Below(16))
  {
  case 0:
  case 1:
    return r.Below(256);
  case 2:
  {
    const u32 any = r();
    return (any & 0x7f800000) == 0x7f800000 ? any ^ 0x40000000 : any;  // no NaN, infinity
  }
  case 3:
    return 0;
  case 4:
  case 5:
    return std::bit_cast<u32>(FLOATS[r.Below(FLOATS.size())]);
  default:
    return Pointer(r);
  }
}

double AnyDouble(Random& r)
{
  constexpr std::array<double, 12> DOUBLES = {
      0.,  -0.,  1., -1., 0.5, 3.1415927410125732, 1e6, -250.25, 0.0001, 4503599627370496.,
      0.1, -7.75};
  if (r.Below(8) == 0)
    return static_cast<double>(std::bit_cast<float>((r() & 0x9fffffff) | 0x20000000));
  return DOUBLES[r.Below(DOUBLES.size())];
}

// Whether an op does something a trial cannot take back: it moves the address space, the clock or
// the caches' and the write pipe's settings
bool Outlives(UGeckoInstruction inst)
{
  if (inst.OPCD != 31)
    return false;
  switch (inst.SUBOP10)
  {
  case 210:  // mtsr
  case 242:  // mtsrin
  case 306:  // tlbie
    return true;
  case 467:  // mtspr
  {
    const u32 spr = inst.SPRU << 5 | inst.SPRL;
    return spr == SPR_DEC || spr == SPR_SDR || spr == SPR_TL_W || spr == SPR_TU_W ||
           (spr >= SPR_IBAT0U && spr <= SPR_DBAT3L) || (spr >= SPR_IBAT4U && spr <= SPR_DBAT7L) ||
           spr == SPR_HID0 || spr == SPR_HID1 || spr == SPR_HID2 || spr == SPR_HID4 ||
           spr == SPR_WPAR || spr == SPR_DMAU || spr == SPR_DMAL || spr == SPR_L2CR ||
           (spr >= SPR_UMMCR0 && spr <= SPR_SIA) || spr == SPR_DABR || spr == SPR_IABR;
  }
  }
  return false;
}

// CoreTiming::GlobalAdvance's stand-in: what the dispatcher calls before a slice
s32 s_slice = 0;
void StartSlice()
{
  Core::System::GetInstance().GetPPCState().downcount = s_slice;
}

struct Side
{
  std::vector<u8> state;
  std::vector<u8> memory;  // the bytes at each place the interpreter wrote
  std::vector<PowerPC::MMU::AotAccesses::Write> to_devices;
};

// Whether two floats, as single or as double bits, are a denormal single and a 0, or two NaNs
template <typename T>
bool OddFloats(T a, T b)
{
  constexpr T MAGNITUDE = static_cast<T>(~T{0}) >> 1;
  constexpr T LEAST = sizeof(T) == 4 ? T(0x00800000) : T(0x3810000000000000);  // 2^-126
  a &= MAGNITUDE;
  b &= MAGNITUDE;
  constexpr T INF = sizeof(T) == 4 ? T(0x7f800000) : T(0x7ff0000000000000);
  if (a > INF && b > INF)
    return true;
  return (a == 0 && b != 0 && b < LEAST) || (b == 0 && a != 0 && a < LEAST);
}
}  // namespace

void JitArm64::AotCheck()
{
  const auto start = std::chrono::steady_clock::now();
  State& aot = *m_aot;
  if (aot.disc_blocks.empty())
  {
    fprintf(stderr, "JitArm64 AOT check: the image was not made from the disc\n");
    std::_Exit(2);
  }
  Common::SetEnableAlert(false);
  *const_cast<CPU::State*>(m_system.GetCPU().GetStatePtr()) = CPU::State::Stepping;
  for (const void*& import : m_ppc_state.aot_imports)
    if (import == reinterpret_cast<const void*>(&CoreTiming::GlobalAdvance))
      import = reinterpret_cast<const void*>(&StartSlice);

  auto& memory = m_system.GetMemory();
  const std::array<std::span<u8>, 3> banks = {
      std::span(memory.GetRAM(), memory.GetRamSize()),
      std::span(memory.GetEXRAM(), memory.GetExRamSizeReal()),
      std::span(memory.GetL1Cache(), memory.GetL1CacheSize())};
  const auto bank_of = [](u32 physical) {
    return physical >> 28 == 0xE ? 2 : physical >> 28 ? 1 : 0;
  };
  std::array<std::vector<u8>, 3> first;  // the banks' contents before any trial
  Random fill{1};
  for (size_t b = 0; b < banks.size(); b++)
  {
    for (size_t i = 0; i + 4 <= banks[b].size(); i += 4)
    {
      const u32 word = Common::swap32(AnyWord(fill));
      memcpy(&banks[b][i], &word, 4);
    }
    first[b].assign(banks[b].begin(), banks[b].end());
  }
  const auto put = [&](u32 address, u32 word) {
    const u32 physical = address & 0x3fffffff, swapped = Common::swap32(word);
    const u32 at = physical & 0x0fffffff;
    memcpy(&banks[bank_of(physical)][at], &swapped, 4);
    memcpy(&first[bank_of(physical)][at], &swapped, 4);
  };
  u32 top = 0;
  for (const FixedCode& c : aot.disc_code)
  {
    for (u32 i = 0; i < c.nwords; i++)
      put(c.address + 4 * i, c.words[i]);
    top = std::max(top, c.address + 4 * c.nwords);
  }

  // (before the state is copied: every store to a device is made in C++ then, which notes it)
  PowerPC::MMU::AotAccesses accesses;
  m_mmu.SetAotAccesses(&accesses);

  // What every trial starts from: the machine as it booted, with what a running game has set
  auto& ppc = m_ppc_state;
  HID0(ppc).ICE = 0;  // each fetch is of memory, which this rewrites
  HID2(ppc).PSE = 1;
  HID2(ppc).LSQE = 1;
  HID2(ppc).LCE = 1;
  std::vector<u8> base_state(STATE_SIZE);
  memcpy(base_state.data(), &ppc, STATE_SIZE);
  const auto begin_trial = [&](u32 ea, u32 flags, u32 trial, s32 slice, auto&& code_address) {
    memcpy(static_cast<void*>(&ppc), base_state.data(), STATE_SIZE);
    ppc.fpscr.Hex = 4;                  // as games run: non-IEEE, to nearest
    PowerPC::RoundingModeUpdated(ppc);  // before the draws, which round
    Random r{(static_cast<u64>(ea) << 32 | flags) * 31 + trial + (slice ? MOST_TRIALS : 0)};
    r();
    for (u32& gpr : ppc.gpr)
      gpr = AnyWord(r);
    ppc.gpr[1] = Pointer(r) & ~31u;
    for (auto& ps : ppc.ps)
    {
      const double one = AnyDouble(r);
      ps.SetBoth(one, r.Below(2) ? one : static_cast<float>(AnyDouble(r)));
    }
    ppc.cr.Set(r());
    ppc.xer_ca = r.Below(2);
    ppc.xer_so_ov = static_cast<u8>(r.Below(4));
    LR(ppc) = slice ? code_address(r) : Pointer(r);
    CTR(ppc) = trial % 2 ? r.Below(3) : slice ? code_address(r) : Pointer(r);
    SRR0(ppc) = Pointer(r);
    SRR1(ppc) = 0x0000b032;
    GQR(ppc, 0) = 0;
    constexpr std::array<u32, 5> TYPES = {0, 4, 5, 6, 7};
    for (u32 i = 1; i < 8; i++)
    {
      const u32 half = r.Below(16) << 8 | TYPES[r.Below(TYPES.size())];
      ppc.spr[SPR_GQR0 + i] = half << 16 | half;
    }
    ppc.msr.Hex = 0;
    ppc.msr.EE = 1;
    ppc.msr.IR = ppc.msr.DR = (flags & FEATURE_FLAG_MSR_IR) != 0;
    ppc.msr.FP = slice || trial != 1;  // a float op's block, once, with floats switched off
    ppc.feature_flags = static_cast<CPUEmuFeatureFlags>(flags & 0xff);
    ppc.Exceptions = 0;
    ppc.downcount = s_slice = slice;
    ppc.reserve = false;
    ppc.pc = ppc.npc = ea;
    m_system.GetJitInterface().UpdateMembase();
  };

  struct Written
  {
    u8* at;
    u32 size, data, before;
    bool single;
  };
  std::vector<Written> written;  // the interpreter's writes to RAM, by host address
  const auto place = [&](const PowerPC::MMU::AotAccesses::Write& w) -> u8* {
    const std::span<u8> bank = banks[bank_of(w.address)];
    const u32 at = w.address & (bank_of(w.address) == 0 ? memory.GetRamMask() : 0x0fffffff);
    return at + w.size <= bank.size() ? &bank[at] : nullptr;
  };
  const auto first_at = [&](const u8* at) -> const u8* {
    for (size_t b = 0; b < banks.size(); b++)
      if (at >= banks[b].data() && at < banks[b].data() + banks[b].size())
        return &first[b][at - banks[b].data()];
    return at;
  };
  const auto take = [&](Side* side) {
    PowerPC::SettleFPRF(ppc);
    side->state.assign(reinterpret_cast<const u8*>(&ppc),
                       reinterpret_cast<const u8*>(&ppc) + STATE_SIZE);
    side->memory.clear();
    for (const Written& w : written)
      side->memory.insert(side->memory.end(), w.at, w.at + w.size);
    side->to_devices = accesses.to_devices;
    for (const Written& w : written)
      memcpy(w.at, first_at(w.at), w.size);
    accesses = {};
  };

  u64 trials = 0, not_installed = 0, strays = 0, misaligned = 0, odd_floats = 0, runs = 0,
      run_blocks = 0, left = 0;
  u32 checked = 0, outlive = 0, broken = 0, unproven = 0, unlinked = 0;
  std::map<std::string, u32> differ_in;
  const auto sweep = [&](u32 ea) {
    for (size_t b = 0; b < banks.size(); b++)
    {
      if (!memcmp(banks[b].data(), first[b].data(), first[b].size()))
        continue;
      const auto [at, _] = std::ranges::mismatch(banks[b], first[b]);
      fprintf(stderr,
              "JitArm64 AOT check: by %08x, memory the interpreter did not write: bank %zu +%zx\n",
              ea, b, static_cast<size_t>(at - banks[b].begin()));
      strays++;
      std::ranges::copy(first[b], banks[b].begin());
    }
  };
  // The first thing the two sides do not agree on, or nothing; ODD_FLOAT for OddFloats
  constexpr std::string_view ODD_FLOAT = "odd float";
  const auto difference = [&](const Side& image, const Side& interp) -> std::string {
    const auto* const a = reinterpret_cast<const PowerPC::PowerPCState*>(image.state.data());
    const auto* const b = reinterpret_cast<const PowerPC::PowerPCState*>(interp.state.data());
    if (a->pc != b->pc)
      return fmt::format("next address: {:08x}, interpreter {:08x}", a->pc, b->pc);
    if (a->downcount != b->downcount)
      return fmt::format("cycles: {}, interpreter {}", -a->downcount, -b->downcount);
    if (image.memory != interp.memory)
    {
      const size_t at =
          std::ranges::mismatch(image.memory, interp.memory).in1 - image.memory.begin();
      // Each byte's last write: where in `memory`, and of what
      struct Last
      {
        size_t offset;
        const Written* write;
      };
      std::unordered_map<const u8*, Last> last;
      const u8* byte = nullptr;
      size_t offset = 0;
      for (const Written& w : written)
      {
        for (u32 i = 0; i < w.size; i++, offset++)
        {
          last[w.at + i] = {offset, &w};
          if (offset == at)
            byte = w.at + i;
        }
      }
      // The float that byte is of: the write itself, or, the MMU having split a store that is not
      // aligned, any four bytes in a row that singles' writes left
      const Written& of = *last[byte].write;
      for (const u8* word = of.size == 4 ? of.at : byte - 3; word <= byte; word++)
      {
        u32 ours = 0, theirs = 0;
        bool single = true;
        for (u32 i = 0; i < 4; i++)
        {
          const auto it = last.find(word + i);
          single = single && it != last.end() && it->second.write->single;
          if (!single)
            break;
          ours = ours << 8 | image.memory[it->second.offset];
          theirs = theirs << 8 | interp.memory[it->second.offset];
        }
        if (single && OddFloats(ours, theirs))
          return std::string(ODD_FLOAT);
        if (of.size == 4)
          break;
      }
      // A NaN stored over part of another float, or part of it under one: which NaN it was is then
      // part of that float's value, and of whatever was read back from there
      std::string near;
      for (const Written& w : written)
      {
        if (w.at > byte - 8 && w.at < byte + 8)
          near +=
              fmt::format(" {}{:+}:{}={:x}", w.single ? "single" : "", w.at - byte, w.size, w.data);
        if (!last[byte].write->single || !w.single || w.size != 4 ||
            (w.data & 0x7fffffff) <= 0x7f800000 || byte < w.at || byte >= w.at + 4)
          continue;
        if (std::ranges::any_of(written, [&](const Written& o) {
              return o.at != w.at && o.at < w.at + w.size && w.at < o.at + o.size;
            }))
          return std::string(ODD_FLOAT);
      }
      const size_t from = at < 4 ? 0 : (at & ~size_t{3}) - 4;
      const auto text = [&](const std::vector<u8>& bytes) {
        return fmt::format("{:02x}", fmt::join(std::span(bytes).subspan(from).first(
                                                   std::min<size_t>(12, bytes.size() - from)),
                                               ""));
      };
      return fmt::format(
          "memory: byte {} of {} written, from {}: {}, interpreter {}; writes near{}", at,
          interp.memory.size(), from, text(image.memory), text(interp.memory), near);
    }
    for (u32 i = 0; i < 32; i++)
      if (a->gpr[i] != b->gpr[i])
        return fmt::format("gpr: r{} {:08x}, interpreter {:08x}, at {:08x}", i, a->gpr[i],
                           b->gpr[i], a->pc);
    using Access = PowerPC::MMU::AotAccesses::Write;
    const auto same_place = [](const Access& x, const Access& y) {
      return x.address == y.address && x.size == y.size && x.read == y.read;
    };
    if (const auto [ours, theirs] = std::ranges::mismatch(
            image.to_devices, interp.to_devices,
            [&](const Access& x, const Access& y) { return same_place(x, y) && x.data == y.data; });
        ours != image.to_devices.end() || theirs != interp.to_devices.end())
    {
      const size_t at = ours - image.to_devices.begin();
      const auto text = [at](const auto& writes) {
        return at < writes.size() ?
                   fmt::format("{} {:08x} = {:x} ({})", writes[at].read ? "read" : "write",
                               writes[at].address, writes[at].data, writes[at].size) :
                   std::string("none");
      };
      if (at < image.to_devices.size() && at < interp.to_devices.size() &&
          same_place(*ours, *theirs) && theirs->single && OddFloats(ours->data, theirs->data))
        return std::string(ODD_FLOAT);
      return fmt::format("devices: access {}: {}, interpreter {}", at, text(image.to_devices),
                         text(interp.to_devices));
    }
    for (u32 i = 0; i < 32; i++)
    {
      const std::array<std::pair<u64, u64>, 2> pairs = {
          std::pair{a->ps[i].PS0AsU64(), b->ps[i].PS0AsU64()},
          std::pair{a->ps[i].PS1AsU64(), b->ps[i].PS1AsU64()}};
      for (u32 half = 0; half < 2; half++)
      {
        const auto [ours, theirs] = pairs[half];
        if (ours != theirs)
          return OddFloats(ours, theirs) ?
                     std::string(ODD_FLOAT) :
                     fmt::format("float: f{} ps{} {:016x}, interpreter {:016x}", i, half, ours,
                                 theirs);
      }
    }
    if (a->cr.Get() != b->cr.Get())
      return fmt::format("cr: {:08x}, interpreter {:08x}", a->cr.Get(), b->cr.Get());
    if (a->xer_ca != b->xer_ca || a->xer_so_ov != b->xer_so_ov ||
        a->xer_stringctrl != b->xer_stringctrl)
      return fmt::format("xer: {:x} {:x}, interpreter {:x} {:x}", a->xer_ca, a->xer_so_ov,
                         b->xer_ca, b->xer_so_ov);
    constexpr u32 RESERVED = 0x800;  // a bit of the FPSCR the interpreter keeps at 0
    if ((a->fpscr.Hex ^ b->fpscr.Hex) & ~RESERVED)
      return fmt::format("fpscr: {:08x}, interpreter {:08x}", a->fpscr.Hex, b->fpscr.Hex);
    if (a->msr.Hex != b->msr.Hex || a->feature_flags != b->feature_flags ||
        a->Exceptions != b->Exceptions)
      return fmt::format("msr: {:08x} {:x}, interpreter {:08x} {:x}", a->msr.Hex, a->Exceptions,
                         b->msr.Hex, b->Exceptions);
    if (a->reserve != b->reserve || (a->reserve && a->reserve_address != b->reserve_address))
      return "reservation";
    for (u32 i = 0; i < 1024; i++)
    {
      // the copies of the time base and of XER are made when they are read
      if (a->spr[i] != b->spr[i] && i != SPR_TL && i != SPR_TU && i != SPR_XER)
        return fmt::format("spr: {} {:08x}, interpreter {:08x}", i, a->spr[i], b->spr[i]);
    }
    return {};
  };

  // Every block of `module` (or -1), loaded at `base`
  const auto check_blocks = [&](s32 module, u32 base) {
    const auto in_image = [&](u32 pc, u32 flags) {
      const bool ours = module >= 0 && aot.modules[module].Holds(pc - base);
      const u64 key = ours ? AotKey(pc - base, ModuleFlags(module, flags)) : AotKey(pc, flags);
      return std::ranges::binary_search(aot.disc_blocks, key, {}, &DiscBlock::Key);
    };
    // A block of the code that is loaded, for the flags of the block being checked
    u32 want_flags = 0;
    const auto code_address = [&](Random& r) {
      for (;;)
      {
        const DiscBlock& b = aot.disc_blocks[r.Below(static_cast<u32>(aot.disc_blocks.size()))];
        if ((b.flags & 0xff) != want_flags || (ModuleOf(b.flags) != module && b.flags > 0xff))
          continue;
        return b.flags > 0xff ? b.ea + base : b.ea;
      }
    };
    // Installs the image's block at the live pc, once, before the interpreter compiles its own
    // there (AotMiss installs none after that)
    enum class Ready
    {
      Yes,
      No,
      Outlives
    };
    std::unordered_map<u64, Ready> refused;
    const auto install = [&]() {
      const u32 pc = ppc.pc;
      if (blocks.GetBlockFromStartAddress(pc, ppc.feature_flags))
        return Ready::Yes;
      const u64 key = AotKey(pc, ppc.feature_flags);
      if (const auto it = refused.find(key); it != refused.end())
        return it->second;
      if (!in_image(pc, ppc.feature_flags))
        return Ready::No;
      analyzer.Analyze(pc, &code_block, &m_code_buffer, m_code_buffer.size());
      const std::span ops(m_code_buffer.data(), code_block.m_num_instructions);
      if (std::ranges::any_of(ops, [](const auto& op) { return Outlives(op.inst); }))
        return refused[key] = Ready::Outlives;
      const u64 installs = aot.stats.installs;
      AotMiss(pc);
      return aot.stats.installs == installs ? refused[key] = Ready::No : Ready::Yes;
    };
    const auto names = [&](u32 ea, u32 flags) {
      begin_trial(ea, flags, 0, 0, code_address);
      analyzer.Analyze(ea, &code_block, &m_code_buffer, m_code_buffer.size());
      std::string text;
      for (u32 i = 0; i < code_block.m_num_instructions; i++)
        text += fmt::format(" {}", m_code_buffer[i].opinfo->opname);
      return text;
    };
    // One trial: the difference, nothing where there is none, or why it is not counted
    enum class Trial
    {
      Agrees,
      Differs,
      Dropped
    };
    std::string what;
    struct Step
    {
      u32 pc;
      s32 spent;  // cycles, this block's and those before it
    };
    std::vector<Step> steps;  // the interpreter's, in the image's code
    const auto run_trial = [&](u32 ea, u32 flags, u32 trial, s32 slice) {
      Side image, interp;
      accesses = {};
      begin_trial(ea, flags, trial, slice, code_address);
      bool unaligned = false, leaves = false;
      steps.clear();
      do
      {
        // JitArm64 lets a problem state run privileged ops
        leaves = ppc.msr.PR || install() != Ready::Yes;
        if (leaves)
          break;
        const u32 pc = ppc.pc;
        m_aot_ci->AotExecuteOneBlock();
        steps.push_back({pc, slice - ppc.downcount});
        unaligned = (ppc.Exceptions & EXCEPTION_ALIGNMENT) != 0 || ppc.pc == 0x600;
      } while (ppc.downcount > 0 && !unaligned);
      written.clear();
      for (const auto& w : accesses.to_ram)
        if (u8* const at = place(w))
          written.push_back({at, w.size, w.data, w.before, w.single});
      // What the image of an earlier trial wrote and nobody has seen, before take() covers it: the
      // interpreter's first write to a place found other than the first contents there
      std::unordered_set<const u8*> seen;
      for (const Written& w : written)
      {
        for (u32 i = 0; i < w.size; i++)
        {
          if (seen.insert(w.at + i).second &&
              static_cast<u8>(w.before >> 8 * (w.size - 1 - i)) != *first_at(w.at + i))
          {
            fprintf(stderr,
                    "JitArm64 AOT check: before %08x, a write the interpreter did not make\n", ea);
            strays++;
          }
        }
      }
      take(&interp);
      misaligned += unaligned;
      left += leaves && !unaligned;
      if (unaligned || leaves)
        return Trial::Dropped;
      const u64 interpreted = aot.stats.interp_blocks;
      begin_trial(ea, flags, trial, slice, code_address);
      reinterpret_cast<void (*)(PowerPC::PowerPCState*)>(const_cast<u8*>(enter_code))(&ppc);
      take(&image);
      if (++trials % SWEEP_EVERY == 0)
        sweep(ea);
      what = aot.stats.interp_blocks != interpreted ? "image: a block was interpreted" :
                                                      difference(image, interp);
      if (what == ODD_FLOAT)
      {
        odd_floats++;
        return Trial::Dropped;
      }
      if (slice)
      {
        runs++;
        run_blocks += steps.size();
      }
      return what.empty() ? Trial::Agrees : Trial::Differs;
    };

    ClearCache();
    u32 since_clear = 0;
    for (const DiscBlock& block : aot.disc_blocks)
    {
      if (ModuleOf(block.flags) != module)
        continue;
      if (++since_clear % 8192 == 0)
      {
        ClearCache();
        refused.clear();
      }
      const u32 ea = block.ea + base, flags = block.flags & 0xff;
      want_flags = flags;
      begin_trial(ea, flags, 0, 0, code_address);
      if (const Ready is = install(); is != Ready::Yes)
      {
        accesses = {};
        if (is == Ready::Outlives)
        {
          outlive++;
          continue;
        }
        if (not_installed++ < 20)
          fprintf(stderr, "JitArm64 AOT check: %08x (flags %x) was not installed |%s\n", ea,
                  block.flags, names(ea, flags).c_str());
        sweep(ea);
        continue;
      }
      checked++;
      const auto report = [&](u32 trial, s32 slice) {
        broken++;
        const std::string kind = (slice ? "run " : "") + what.substr(0, what.find(':'));
        if (differ_in[kind]++ < 40)
        {
          fprintf(
              stderr, "JitArm64 AOT check: module %d, %x (flags %x), trial %u, slice %d: %s |%s\n",
              module, block.ea, block.flags, trial, slice, what.c_str(), names(ea, flags).c_str());
          sweep(ea);
        }
      };
      u32 compared = 0;
      bool agrees = true;
      for (u32 trial = 0; trial < MOST_TRIALS && compared < TRIALS && agrees; trial++)
      {
        const Trial result = run_trial(ea, flags, trial, 0);
        compared += result != Trial::Dropped;
        agrees = result != Trial::Differs;
        if (!agrees)
          report(trial, 0);
      }
      unproven += compared == 0;
      compared = 0;
      for (u32 trial = 0; trial < MOST_RUNS && compared < RUNS && agrees; trial++)
      {
        const s32 slice =
            compared == 0 ? LONG_SLICE : 1 + static_cast<s32>(ea / 4 + 17 * trial) % 48;
        Trial result = run_trial(ea, flags, trial, slice);
        // A run that leaves the image's code ends before it does, where it crossed a link
        if (const s32 spent = steps.empty() ? 0 : steps.back().spent;
            result == Trial::Dropped && steps.size() > 1 && spent > 0 && spent < slice)
          result = run_trial(ea, flags, trial, spent);
        compared += result != Trial::Dropped;
        agrees = result != Trial::Differs;
        if (!agrees)
        {
          // The shortest run that differs, and its last block
          const std::vector<Step> all = steps;
          const std::string whole = what;
          Step last{};
          for (const Step& step : all)
          {
            last = step;
            if (step.spent > 0)
            {
              const Trial part = run_trial(ea, flags, trial, step.spent);
              agrees = part == Trial::Dropped;  // it comes of what dropped the shorter run
              if (part != Trial::Agrees)
                break;
            }
            what = whole;
          }
          if (agrees)
          {
            compared--;
            continue;
          }
          what += fmt::format(" (parts in {:08x}:{})", last.pc, names(last.pc, flags));
          report(trial, last.spent);
        }
      }
      unlinked += compared == 0 && agrees;
    }
    sweep(0);
  };
  check_blocks(-1, 0);
  for (u32 n = 0; n < aot.modules.size(); n++)
  {
    const Module& m = aot.modules[n];
    for (const u32 base : {(top & 0xffff0000) + 0x00184760, (top & 0xffff0000) + 0x00a0bc40})
    {
      for (u32 offset = m.text; m.Holds(offset); offset += 4)
        put(base + offset, m.WordAt(offset, base));
      check_blocks(static_cast<s32>(n), base);
    }
  }
  std::string kinds;
  for (const auto& [kind, count] : differ_in)
    kinds += fmt::format(" {} {}", kind, count);
  fputs(fmt::format("JitArm64 AOT check: {} blocks run (a module's at each of two bases), {} "
                    "trials: {} blocks differ from the interpreter ({} ), {} not installed, {} "
                    "stray writes; {} runs through {} blocks among them, {} blocks with none; {} "
                    "blocks not run, for an op whose effect would outlive a trial; dropped: {} "
                    "unaligned, {} for a denormal or NaN, {} runs that left the image; {} blocks "
                    "with no trial left; {:.1f} s\n",
                    checked, trials, broken, kinds, not_installed, strays, runs, run_blocks,
                    unlinked, outlive, misaligned, odd_floats, left, unproven,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count())
            .c_str(),
        stderr);
  fflush(stderr);
  std::_Exit(broken || not_installed || strays || unproven ? 3 : 0);
}
