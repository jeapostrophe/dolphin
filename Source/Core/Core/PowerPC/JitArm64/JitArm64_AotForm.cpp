// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// The form of the blocks of an image made from the disc (JitArm64_AotDisc.cpp). They are compiled
// for energy as well as size (retro-trainer PLAN RT-140; cores/AOT-DESIGN.md, "Better code for the
// blocks"), and otherwise than a shape run compiles them (JitArm64_Aot.h, "AOT-shaped code"):
// they keep each block's boundaries, its cycles and where its time is checked, and the guest's
// state wherever anything else can see it.
//
// - What seldom runs is after the block, not in its way (JitArm64::DoJitInOneRange).
// - Page lookups are shared ("Page lookups", below).
// - A fused multiply-add's error terms are worked out only where its result is a tie.
// - The class of a float result is worked out when something reads it ("The float status").
// - Graphics commands are written without a call of C++ ("The gather pipe").
// - The cycle count and the busiest guest registers stay in host registers ("The cycle count",
//   "The registers kept").
//
// The exits (JitArm64::AotWriteLinkedExit). A link's slot (JitArm64_Aot.cpp, "Links") holds null
// while its block is not installed. An exit with time left goes on to its block where the slot
// holds one, and straight there: an image has one block a key, so a slot that is not null holds
// that block's code, and the branch to it is fixed when the image is made (DiscCode::Finish), but
// for a block past a branch's reach, entered through the slot. Out of time, or with no block, one
// tail serves: DISPATCHER_PC, then the dispatcher, which looks at the same flags.
//
// The returns, as Dolphin's BLR optimization has them. A call pushes the host address its callee is
// to come back to, with the guest's return address and feature flags; a return pops an entry and
// goes there if they are what the guest returns to, so the processor's own prediction of returns
// holds. Where a return comes to is the calling block's exit to that guest address, with that
// exit's checks. Where they are not (a thread switch, a longjmp, a call that was interpreted), the
// stack is emptied and the dispatcher takes the return. An entry holds good as long as the image is
// mapped, but for a module's: its exit is relative to a base that may have moved. A module moves
// only in JitArm64::AotMiss, before which the dispatcher empties the stack.
//   The stack is the thread's own, below enter_code's frame, with no guard page, and what the block
// calls in C++ runs below it. So each push looks at how deep it is (JitArm64::AotKeepStackShallow),
// and empties it at RETURN_STACK_SIZE: the calls then on it return through the dispatcher.
//
// The shared code. Three things a block holds at many sites, and seldom or never runs, are in the
// image once for all the sites they are the same for: what a load or store does off plain RAM,
// which the site calls and which returns; and two ends of a block, which it calls and which do not:
// an exit's tail, and an exception raised. After the call to an end the site holds the guest
// address the block leaves for (in a module, its offset). JitArm64_AotDisc.cpp places the pieces.

#include "Core/PowerPC/JitArm64/JitArm64_Aot.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "Common/CommonTypes.h"
#include "Common/ScopeGuard.h"
#include "Core/HW/GPFifo.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/JitArm64/JitArm64_RegCache.h"
#include "Core/PowerPC/JitArm64/Jit_Util.h"
#include "Core/PowerPC/JitArmCommon/BackPatch.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"

using namespace Arm64Gen;
using namespace JitArm64Aot;

void JitArm64Aot::EmitFault(const std::string& what)
{
  fprintf(stderr, "JitArm64 AOT emit: no image: %s\n", what.c_str());
  fflush(stderr);
  std::_Exit(3);
}

void JitArm64::AotStartUnit()
{
  m_aot->imports.unresolved_in_unit = 0;
  m_aot->unhandled_in_unit = 0;
  m_aot->facts.clear();
  m_aot->leaves.clear();
  m_aot->shared_calls.clear();
  m_aot->branches.clear();
  ForgetHostBases();
}

// The first compile gives the near code's size, which does not depend on where the far code is, as
// long as a branch reaches it; the second has the far code there.
bool JitArm64::DoJitInOneRange(u32 em_address, JitBlock* b, u32 nextPC)
{
  u8* const start = GetWritableCodePtr();
  u8* const end = GetWritableCodeEnd();
  m_aot->far_follows = true;
  Common::ScopeGuard inline_again([&] { m_aot->far_follows = false; });
  constexpr size_t ROOM = 512 * 1024;  // more than any block, and less than a CBZ reaches
  if (static_cast<size_t>(end - start) < 2 * ROOM)
    return false;
  m_far_code.SetCodePtr(start + ROOM, end);
  if (!DoJit(em_address, b, nextPC))
    return false;
  const u8* const near_end = GetCodePtr();
  SetCodePtr(start, end);
  m_far_code.SetCodePtr(const_cast<u8*>(near_end), end);
  if (!DoJit(em_address, b, nextPC))
    return false;
  if (GetCodePtr() != near_end)
    EmitFault(fmt::format("{:08x}: two sizes of its near code", em_address));
  SetCodePtr(m_far_code.GetWritableCodePtr(), end);
  return true;
}

void JitArm64::InFarCode(const std::function<void()>& emit)
{
  const bool switch_to_far_code = !IsInFarCode();
  if (switch_to_far_code)
    SwitchToFarCode();
  emit();
  if (switch_to_far_code)
    SwitchToNearCode();
}

void JitArm64::AotShareTail(u32 destination, const std::function<void()>& emit)
{
  AotLeaves(destination);
  const std::optional<u32> offset = AotUnitOffset(destination);
  AotCallShared(offset.value_or(destination));
  // The piece is written after all the block has so far, and taken out again
  InFarCode([&] {
    const u8* const begin = GetCodePtr();
    LDR(IndexType::Unsigned, DISPATCHER_PC, ARM64Reg::X30, 0);
    if (offset)
    {
      LDR(IndexType::Unsigned, ARM64Reg::W30, PPC_REG,
          PPCSTATE_OFF(aot_module_base) + 4 * static_cast<u32>(m_aot->unit_module));
      ADD(DISPATCHER_PC, DISPATCHER_PC, ARM64Reg::W30);
    }
    emit();
    AotTakeShared(begin);
  });
}

void JitArm64::AotCallShared(std::optional<u32> destination)
{
  m_aot->shared_calls.push_back(
      {static_cast<u32>(GetCodePtr() - js.curBlock->normalEntry), 0, destination});
  // written once the piece has its place
  BRK(102);
  if (destination)
    BRK(102);
}

void JitArm64::AotTakeShared(const u8* begin)
{
  // Past the near code's end lies the far code
  if (!IsInFarCode())
    EmitFault("a shared piece written over a block's far code");
  std::vector<u8> piece(begin, GetCodePtr());
  SetCodePtrUnsafe(const_cast<u8*>(begin), GetWritableCodeEnd(), HasWriteFailed());
  const auto [it, fresh] = m_aot->shared_of.emplace(piece, static_cast<u32>(m_aot->shared.size()));
  if (fresh)
    m_aot->shared.push_back(std::move(piece));
  m_aot->shared_calls.back().piece = it->second;
}

void JitArm64::AotWriteLinkedExit(u32 destination, u8* pushed, u32 return_address)
{
  const u32 k = AotLinkSlot(destination);
  if (k == UINT32_MAX)  // the table is full, and the emit writes no image
    return;
  const FixupBranch out_of_time = B(CC_LE);
  if (AotSkipWait(destination))
    CMP(CYCLES, 0);  // the flags again: time is left
  AotLoadLinkSlot(k);
  const FixupBranch no_block = CBZ(ARM64Reg::X30);
  m_aot->branches.push_back(
      {static_cast<u32>(GetCodePtr() - js.curBlock->normalEntry), AotLinkKey(destination)});
  if (pushed)
  {
    BLR(ARM64Reg::X30);
    AotReturnsHere(pushed, return_address);
  }
  else
  {
    BR(ARM64Reg::X30);
  }

  InFarCode([&] {
    SetJumpTarget(out_of_time);
    SetJumpTarget(no_block);
    AotShareTail(destination, [&] { B(dispatcher); });
  });
}

void JitArm64::AotKeepStackShallow(ARM64Reg temp)
{
  LDR(IndexType::Unsigned, temp, PPC_REG, PPCSTATE_OFF(stored_stack_pointer));
  SUB(temp, ARM64Reg::SP, temp, ArithOption(temp, ExtendSpecifier::UXTX));
  ADD(temp, temp, RETURN_STACK_SIZE >> 12, true);
  LSR(temp, temp, 63);  // (a TBNZ would not reach the far code)
  const FixupBranch full = CBNZ(temp);
  const bool switch_to_far_code = !IsInFarCode();
  FixupBranch over;
  if (switch_to_far_code)
    SwitchToFarCode();
  else
    over = B();
  SetJumpTarget(full);
  ResetStack(temp);
  const FixupBranch emptied = B();
  if (switch_to_far_code)
    SwitchToNearCode();
  else
    SetJumpTarget(over);
  SetJumpTarget(emptied);
}

u8* JitArm64::AotPushReturn(u32 return_address, ARM64Reg reg)
{
  // (W0 and W1 were the downcount's)
  if (reg == ARM64Reg::INVALID_REG || DecodeReg(reg) <= DecodeReg(ARM64Reg::W1))
  {
    reg = ARM64Reg::W1;
    GuestAddress2R(reg, return_address);
  }
  if (const u64 flags = m_ppc_state.feature_flags)
  {
    ORRI2R(ARM64Reg::X1, EncodeRegTo64(reg), flags << 32, ARM64Reg::X0);
    reg = ARM64Reg::X1;
  }
  AotKeepStackShallow(ARM64Reg::X0);
  u8* const pushed = GetWritableCodePtr();
  ADR(ARM64Reg::X0, 0);
  STP(IndexType::Pre, ARM64Reg::X0, EncodeRegTo64(reg), ARM64Reg::SP, -16);
  return pushed;
}

void JitArm64::AotReturnsHere(u8* pushed, u32 return_address)
{
  ARM64XEmitter(pushed, pushed + 4).ADR(ARM64Reg::X0, static_cast<s32>(GetCodePtr() - pushed));
  AotWriteLinkedExit(return_address);
}

// Page lookups. In the AOT form an access finds its page's host address in a table, and takes the
// slow path where there is none. In an image from the disc, accesses at offsets from one guest
// register share a lookup where three or more follow each other in a block (a HostBase): the first
// makes the host address of the lowest of them, if the whole of what they cover lies in the page it
// found, and 0 otherwise; the others read or write off that, or take their own slow path where it
// is 0, which is right for any address. So an access goes the fast way only where its own lookup
// would have sent it to the same place. Nothing between them may move that place: what is mapped
// where changes only in an op run by the interpreter (FallBackToInterpreter ends the bases) or at
// the end of a block.

void JitArm64::AddressFromGuest(ARM64Reg addr, u32 guest, s32 offset, bool update, ARM64Reg scratch)
{
  const ARM64Reg base = gpr.R(guest);
  const u8* const begin = GetCodePtr();
  ADDI2R(addr, base, offset, scratch);
  m_guest_offset = {begin, GetCodePtr(), addr, base, static_cast<int>(guest), update ? 0 : offset,
                    update};
}

const JitArm64::HostBase* JitArm64::FindHostBase(const GuestOffset& from, s32 size) const
{
  if (from.update || from.end != GetCodePtr())
    return nullptr;
  const auto it = std::ranges::find_if(m_host_bases, [&](const HostBase& b) {
    const s32 at = from.offset - b.low;
    // (an offset one instruction holds)
    return b.guest == from.guest && at >= 0 && from.offset + size <= b.end &&
           (at % size == 0 || at < 256);
  });
  return it == m_host_bases.end() ? nullptr : &*it;
}

JitArm64::HostBase* JitArm64::MakeHostBase(const GuestOffset& from, s32 size)
{
  const auto free = std::ranges::find(m_host_bases, -1, &HostBase::guest);
  // (a load that writes over the register it is addressed by, and does not update it)
  if (free == m_host_bases.end() || (!from.update && js.op->regsOut[from.guest]))
    return nullptr;

  const u32 here = static_cast<u32>(js.op - m_code_buffer.data());
  HostBase base{free->host, from.guest, from.offset, 0, here};
  base.end = base.low + size;
  u32 uses = 0;
  const auto use = [&](u32 op, s32 begin, s32 bytes, u32 count) {
    base.low = std::min(base.low, begin);
    base.end = std::max(base.end, begin + bytes);
    base.last = op;
    uses += count;
  };
  // the rest of an lmw or stmw
  if (const UGeckoInstruction inst = js.op->inst; inst.OPCD == 46 || inst.OPCD == 47)
  {
    const s32 rest = inst.SIMM_16 + 4 * (32 - static_cast<s32>(inst.RD)) - from.offset;
    use(here, from.offset, rest, rest / 4 - 1);
  }
  for (u32 i = here + 1; i < code_block.m_num_instructions; i++)
  {
    const PPCAnalyst::CodeOp& op = m_code_buffer[i];
    const UGeckoInstruction inst = op.inst;
    if (op.skip)
      continue;
    if (static_cast<int>(inst.RA) == from.guest && !AotHasRelocatedHalf(op.address))
    {
      switch (inst.OPCD)
      {
      case 34:  // lbz
      case 38:  // stb
        use(i, inst.SIMM_16, 1, 1);
        break;
      case 40:  // lhz
      case 42:  // lha
      case 44:  // sth
        use(i, inst.SIMM_16, 2, 1);
        break;
      case 32:  // lwz
      case 36:  // stw
      case 48:  // lfs
      case 52:  // stfs
        use(i, inst.SIMM_16, 4, 1);
        break;
      case 50:  // lfd
      case 54:  // stfd
        use(i, inst.SIMM_16, 8, 1);
        break;
      case 46:  // lmw
      case 47:  // stmw
        if (!op.regsOut[from.guest])
          use(i, inst.SIMM_16, 4 * (32 - static_cast<s32>(inst.RD)), 32 - inst.RD);
        break;
      case 56:  // psq_l
      case 60:  // psq_st
        if (js.assumeNoPairedQuantize)
          use(i, inst.SIMM_12, inst.W ? 4 : 8, 1);
        break;
      }
    }
    if (op.regsOut[from.guest])
      break;
  }
  // (what the offsets of FindHostBase and EmitHostBase reach)
  if (uses < 2 || base.end - base.low >= 4096)
    return nullptr;
  *free = base;
  return &*free;
}

void JitArm64::EmitHostBase(const HostBase& base, s32 offset)
{
  constexpr u64 OUTSIDE = ~static_cast<u64>(PowerPC::BAT_PAGE_SIZE - 1);
  const s32 below = offset - base.low, size = base.end - base.low;
  // X0: bits outside the page where the window begins below it or ends past it
  ADD(base.host, ARM64Reg::X30, ARM64Reg::X0);
  if (below)
  {
    SUB(base.host, base.host, below);
    SUB(ARM64Reg::X0, ARM64Reg::X0, below);
    ADD(ARM64Reg::X30, ARM64Reg::X0, size - 1);
    ORR(ARM64Reg::X0, ARM64Reg::X0, ARM64Reg::X30);
  }
  else
  {
    ADD(ARM64Reg::X0, ARM64Reg::X0, size - 1);
  }
  TST(ARM64Reg::X0, LogicalImm(OUTSIDE, GPRSize::B64));
  CSEL(base.host, base.host, ARM64Reg::ZR, CC_EQ);
}

// A load or store of `RS` through a base, swapped as it is anywhere
void JitArm64::AccessThroughBase(const HostBase& base, u32 flags, ARM64Reg RS, s32 offset)
{
  m_aot->stats.through_bases++;
  const s32 size = static_cast<s32>(BackPatchInfo::GetFlagSize(flags)), at = offset - base.low;
  const bool scaled = at % (size / 8) == 0;
  const bool store = (flags & BackPatchInfo::FLAG_STORE) != 0;
  const bool is_float = (flags & BackPatchInfo::FLAG_FLOAT) != 0;
  ARM64Reg value = is_float ? EncodeRegToDouble(RS) : RS;
  if (store)
  {
    value = ByteswapBeforeStore(this, &m_float_emit, is_float ? ARM64Reg::D0 : ARM64Reg::W1, value,
                                flags, true);
  }
  if (is_float && scaled)
  {
    store ? m_float_emit.STR(size, IndexType::Unsigned, value, base.host, at) :
            m_float_emit.LDR(size, IndexType::Unsigned, value, base.host, at);
  }
  else if (is_float)
  {
    store ? m_float_emit.STUR(size, value, base.host, at) :
            m_float_emit.LDUR(size, value, base.host, at);
  }
  else if (size == 32 && scaled)
  {
    store ? STR(IndexType::Unsigned, value, base.host, at) :
            LDR(IndexType::Unsigned, value, base.host, at);
  }
  else if (size == 32)
  {
    store ? STUR(value, base.host, at) : LDUR(value, base.host, at);
  }
  else if (size == 16 && scaled)
  {
    store ? STRH(IndexType::Unsigned, value, base.host, at) :
            LDRH(IndexType::Unsigned, value, base.host, at);
  }
  else if (size == 16)
  {
    store ? STURH(value, base.host, at) : LDURH(value, base.host, at);
  }
  else
  {
    store ? STRB(IndexType::Unsigned, value, base.host, at) :
            LDRB(IndexType::Unsigned, value, base.host, at);
  }
  if (!store)
    ByteswapAfterLoad(this, &m_float_emit, value, value, flags, true, false);
}

// The gather pipe. Most of what a frame does off plain RAM is a store of graphics commands to it.
// In C++ (GPFifoManager::Write32 and the like) such a store is added to the pipe's bytes, and at 32
// of them sent on. What is added here leaves fewer than 32, so nothing else happens; the store that
// fills the pipe, or one whose address is not exactly the pipe's, is made in C++.
void JitArm64::AotStoreToGatherPipe(u32 flags, ARM64Reg RS, ARM64Reg addr)
{
  // (the address noted is one for translation on)
  if (!(m_ppc_state.feature_flags & FEATURE_FLAG_MSR_DR))
    return;
  const s32 size = static_cast<s32>(BackPatchInfo::GetFlagSize(flags)), bytes = size / 8;
  constexpr s32 PIPE = static_cast<s32>(GPFifo::GATHER_PIPE_SIZE);
  static_assert(PPCSTATE_OFF(gather_pipe_ptr) + 8 == PPCSTATE_OFF(gather_pipe_base_ptr));

  LDR(IndexType::Unsigned, ARM64Reg::W0, PPC_REG, PPCSTATE_OFF(aot_gather_pipe_address));
  CMP(ARM64Reg::W0, EncodeRegTo32(addr));
  const FixupBranch elsewhere = B(CC_NEQ);
  LDP(IndexType::Signed, ARM64Reg::X0, ARM64Reg::X1, PPC_REG, PPCSTATE_OFF(gather_pipe_ptr));
  SUB(ARM64Reg::X1, ARM64Reg::X0, ARM64Reg::X1);
  CMP(ARM64Reg::X1, PIPE - bytes);
  const FixupBranch fills = B(CC_HS);
  if (flags & BackPatchInfo::FLAG_FLOAT)
  {
    const ARM64Reg value =
        ByteswapBeforeStore(this, &m_float_emit, ARM64Reg::D0, EncodeRegToDouble(RS), flags, true);
    m_float_emit.STR(size, IndexType::Post, value, ARM64Reg::X0, bytes);
  }
  else
  {
    const ARM64Reg value = ByteswapBeforeStore(this, &m_float_emit, ARM64Reg::W1, RS, flags, true);
    if (size == 32)
      STR(IndexType::Post, value, ARM64Reg::X0, bytes);
    else if (size == 16)
      STRH(IndexType::Post, value, ARM64Reg::X0, bytes);
    else
      STRB(IndexType::Post, value, ARM64Reg::X0, bytes);
  }
  STR(IndexType::Unsigned, ARM64Reg::X0, PPC_REG, PPCSTATE_OFF(gather_pipe_ptr));
  RET(ARM64Reg::X30);
  SetJumpTarget(elsewhere);
  SetJumpTarget(fills);
}

// The cycle count. Each block takes its cycles from PowerPCState's downcount and tests what is
// left. While the image's code runs the count is in CYCLES, which C++ leaves as it is, and its
// place in memory is out of date. So it is stored before any call of C++, which may ask the time,
// and loaded after it, since a device can end the slice there
// (CoreTimingManager::ForceExceptionCheck); enter_code loads it, and stores it on the way out
// (JitAsm.cpp).
void JitArm64::AotStoreCycles()
{
  if (AotDiscForm())
    STR(IndexType::Unsigned, CYCLES, PPC_REG, PPCSTATE_OFF(downcount));
}

void JitArm64::AotLoadCycles()
{
  if (AotDiscForm())
    LDR(IndexType::Unsigned, CYCLES, PPC_REG, PPCSTATE_OFF(downcount));
}

ARM64Reg JitArm64::LoadDowncount(ARM64Reg temp)
{
  if (AotDiscForm())
    return CYCLES;
  LDR(IndexType::Unsigned, temp, PPC_REG, PPCSTATE_OFF(downcount));
  return temp;
}

void JitArm64::StoreDowncount(ARM64Reg count)
{
  if (!AotDiscForm())
    STR(IndexType::Unsigned, count, PPC_REG, PPCSTATE_OFF(downcount));
}

// The registers kept. The guest registers of HOMES, the busiest of the games that were looked at,
// are in a host register each while the image's code runs, one that C++ leaves as it is. To the
// register cache that is the register's place, as PowerPCState is the others'
// (Arm64GPRCache::Home): nothing is loaded where a block begins or stored where it ends.
// PowerPCState has them only where something in C++ may look at a guest register: an op the
// interpreter runs, a hook, a block the image lacks, and the end of a timing slice, where events
// run and the code may be left.
void JitArm64::AotStoreHomes()
{
  if (!AotDiscForm())
    return;
  for (const Home& home : HOMES)
  {
    STR(IndexType::Unsigned, home.host, PPC_REG,
        home.is_cr ? PPCSTATE_OFF_CR(home.guest) : PPCSTATE_OFF_GPR(home.guest));
  }
}

void JitArm64::AotLoadHomes()
{
  if (!AotDiscForm())
    return;
  for (const Home& home : HOMES)
  {
    LDR(IndexType::Unsigned, home.host, PPC_REG,
        home.is_cr ? PPCSTATE_OFF_CR(home.guest) : PPCSTATE_OFF_GPR(home.guest));
  }
}

// The float status. An op's result has its class put in FPSCR's FPRF bits, a compare's outcome in
// four of the five; and next to nothing reads them but a thread switch, which saves FPSCR. So the
// blocks leave the result and the outcome beside FPSCR, and what they come to is worked out
// (PowerPC::SettleFPRF) by whatever is to read or change those bits: the ops that name FPSCR,
// here or in the interpreter, a block the Cached Interpreter runs, a state being saved, and the end
// of a run. The rest of FPSCR is always as it should be.
void JitArm64::AotLeaveFPRF(bool single, ARM64Reg reg, bool upper)
{
  using State = PowerPC::PowerPCState;
  const s32 at = static_cast<s32>(PPCSTATE_OFF(aot_fprf_result));
  if (upper)
  {
    auto value = gpr.GetScopedReg();
    m_float_emit.UMOV(32, value, reg, 1);
    STR(IndexType::Unsigned, value, PPC_REG, at);
  }
  else if (IsVector(reg))
  {
    m_float_emit.STR(single ? 32 : 64, IndexType::Unsigned,
                     single ? EncodeRegToSingle(reg) : EncodeRegToDouble(reg), PPC_REG, at);
  }
  else
  {
    STR(IndexType::Unsigned, single ? EncodeRegTo32(reg) : EncodeRegTo64(reg), PPC_REG, at);
  }
  // and no compare since
  static_assert(PPCSTATE_OFF(aot_fprf_kind) + 1 == PPCSTATE_OFF(aot_fprf_compare));
  static_assert(State::FPRF_OF_SINGLE == 0);
  if (single)
  {
    STRH(IndexType::Unsigned, ARM64Reg::WZR, PPC_REG, PPCSTATE_OFF(aot_fprf_kind));
    return;
  }
  auto kind = gpr.GetScopedReg();
  MOVZ(kind, State::FPRF_OF_DOUBLE);
  STRH(IndexType::Unsigned, kind, PPC_REG, PPCSTATE_OFF(aot_fprf_kind));
}

void JitArm64::AotSettleFPRF()
{
  if (!AotDiscForm())
    return;
  FixupBranch left, back;
  {
    auto kind = gpr.GetScopedReg();
    LDRH(IndexType::Unsigned, kind, PPC_REG, PPCSTATE_OFF(aot_fprf_kind));
    SUB(kind, kind, PowerPC::PowerPCState::FPRF_SETTLED);
    left = CBNZ(kind);
  }
  InFarCode([&] {
    SetJumpTarget(left);
    const BitSet32 gprs = gpr.GetCallerSavedUsed(), fprs = fpr.GetCallerSavedUsed();
    ABI_PushRegisters(gprs);
    m_float_emit.ABI_PushRegisters(fprs, ARM64Reg::X30);
    ARM64XEmitter::ABI_CallFunction(&PowerPC::SettleFPRF, PPC_REG);
    m_float_emit.ABI_PopRegisters(fprs, ARM64Reg::X30);
    ABI_PopRegisters(gprs);
    back = B();
  });
  SetJumpTarget(back);
}

void JitArm64::EndHostBases()
{
  m_guest_offset = {};
  const u32 done = static_cast<u32>(js.op - m_code_buffer.data()) + js.skipInstructions;
  for (HostBase& base : m_host_bases)
    if (base.last <= done)
      base.guest = -1;
}

void JitArm64::ForgetHostBases()
{
  m_guest_offset = {};
  for (HostBase& base : m_host_bases)
    base.guest = -1;
}
