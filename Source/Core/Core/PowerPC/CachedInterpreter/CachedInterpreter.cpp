// Copyright 2014 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/CachedInterpreter/CachedInterpreter.h"

#include <algorithm>
#include <cmath>
#include <span>
#include <sstream>
#include <utility>

#include <fmt/ostream.h>

#include "Common/CommonTypes.h"
#include "Common/GekkoDisassembler.h"
#include "Common/Logging/Log.h"
#include "Core/ConfigManager.h"
#include "Core/Core.h"
#include "Core/CoreTiming.h"
#include "Core/HLE/HLE.h"
#include "Core/HW/CPU.h"
#include "Core/Host.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/Interpreter/Interpreter_FPUtils.h"
#include "Core/PowerPC/Jit64Common/Jit64Constants.h"
#include "Core/PowerPC/PPCAnalyst.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"

CachedInterpreter::CachedInterpreter(Core::System& system) : JitBase(system), m_block_cache(*this)
{
}

CachedInterpreter::~CachedInterpreter() = default;

void CachedInterpreter::Init()
{
  RefreshConfig();

  AllocCodeSpace(CODE_SIZE);
  ResetFreeMemoryRanges();

  jo.enableBlocklink = false;
  if (m_jit_timing)
  {
    // JitArm64::SetOptimizationEnabled(true)'s options: its blocks are these
    analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE);
    analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_CARRY_MERGE);
    analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_BRANCH_FOLLOW);
    m_system.GetInterpreter().SetPairedFloatStoreRounds(m_jit_timing->RoundsPairedFloatStores());
    m_system.GetInterpreter().SetSignOpsByHostInstruction(m_jit_timing->SignOpsByHostInstruction());
  }

  m_block_cache.Init();

  code_block.m_stats = &js.st;
  code_block.m_gpa = &js.gpa;
  code_block.m_fpa = &js.fpa;
}

void CachedInterpreter::Shutdown()
{
  if (m_jit_timing)
  {
    m_system.GetInterpreter().SetPairedFloatStoreRounds(false);
    m_system.GetInterpreter().SetSignOpsByHostInstruction(false);
  }
  m_block_cache.Shutdown();
}

void CachedInterpreter::ExecuteOneBlock()
{
  const u8* normal_entry = m_block_cache.Dispatch();
  if (!normal_entry)
  {
    Jit(m_ppc_state.pc);
    return;
  }

  auto& ppc_state = m_ppc_state;
  while (true)
  {
    const auto callback = *reinterpret_cast<const AnyCallback*>(normal_entry);
    const u8* payload = normal_entry + sizeof(callback);
    // Direct dispatch to the most commonly used callbacks for better performance
    if (callback == AnyCallbackCast(Interpret<false>)) [[likely]]
    {
      Interpret<false>(ppc_state, *reinterpret_cast<const InterpretOperands*>(payload));
      normal_entry = payload + sizeof(InterpretOperands);
    }
    else if (callback == AnyCallbackCast(Interpret<true>))
    {
      Interpret<true>(ppc_state, *reinterpret_cast<const InterpretOperands*>(payload));
      normal_entry = payload + sizeof(InterpretOperands);
    }
    else
    {
      if (const auto distance = callback(ppc_state, payload))
        normal_entry += distance;
      else
        break;
    }
  }
}

void CachedInterpreter::Run()
{
  auto& core_timing = m_system.GetCoreTiming();

  const CPU::State* state_ptr = m_system.GetCPU().GetStatePtr();
  while (*state_ptr == CPU::State::Running)
  {
    // Start new timing slice
    // NOTE: Exceptions may change PC
    core_timing.Advance();

    do
    {
      ExecuteOneBlock();
    } while (m_ppc_state.downcount > 0 && *state_ptr == CPU::State::Running);
  }
}

void CachedInterpreter::SingleStep()
{
  // Enter new timing slice
  m_system.GetCoreTiming().Advance();
  ExecuteOneBlock();
}

s32 CachedInterpreter::EndBlockIfBranched(PowerPC::PowerPCState& ppc_state,
                                          const EndBlockIfBranchedOperands& operands)
{
  if (ppc_state.npc == operands.next_pc)
    return sizeof(AnyCallback) + sizeof(operands);
  ppc_state.pc = ppc_state.npc;
  ppc_state.downcount -= operands.downcount;
  PowerPC::UpdatePerformanceMonitor(operands.downcount, operands.num_load_stores,
                                    operands.num_fp_inst, ppc_state);
  return 0;
}

// JitArm64::dcbx's loop: as many of a dcbx/addi/bdnz loop's iterations at once as the downcount
// allows (CTR, rB and the downcount left as if they had run, the last one's addi and bdnz to come),
// each line's dcbx as the interpreter does it.
s32 CachedInterpreter::DcbxLoop(PowerPC::PowerPCState& ppc_state, const DcbxLoopOperands& operands)
{
  u32 extra = 0;
  if (ppc_state.downcount > 0)
  {
    const u32 ctr = CTR(ppc_state);
    const u32 by_downcount = static_cast<u32>(ppc_state.downcount / static_cast<s32>(operands.cycles_per_loop));
    extra = std::min(by_downcount, ctr - 1);
    CTR(ppc_state) = ctr - extra;
    ppc_state.downcount -= static_cast<s32>(extra * operands.cycles_per_loop);
  }
  const u32 rb = ppc_state.gpr[operands.rb];
  for (u32 k = 0; k <= extra; k++)
  {
    ppc_state.gpr[operands.rb] = rb + 32 * k;
    operands.func(operands.interpreter, operands.inst);
  }
  return sizeof(AnyCallback) + sizeof(operands);
}

// JitArm64's WriteExceptionExit: past a branch, the pending exceptions are taken before the
// block is charged.
template <bool external>
s32 CachedInterpreter::EndBlockCheckExceptions(PowerPC::PowerPCState& ppc_state,
                                               const EndBlockCheckExceptionsOperands& operands)
{
  if (operands.next_pc != 0 && ppc_state.npc == operands.next_pc)
    return sizeof(AnyCallback) + sizeof(operands);
  if (ppc_state.Exceptions != 0)
  {
    ppc_state.pc = ppc_state.npc;
    if constexpr (external)
      operands.power_pc.CheckExternalExceptions();
    else
      operands.power_pc.CheckExceptions();
  }
  ppc_state.pc = ppc_state.npc;
  ppc_state.downcount -= operands.downcount;
  PowerPC::UpdatePerformanceMonitor(operands.downcount, operands.num_load_stores,
                                    operands.num_fp_inst, ppc_state);
  return 0;
}

s32 CachedInterpreter::StartProfiledBlock(PowerPC::PowerPCState& ppc_state,
                                          const StartProfiledBlockOperands& operands)
{
  JitBlock::ProfileData::BeginProfiling(operands.profile_data);
  return sizeof(AnyCallback) + sizeof(operands);
}

template <bool profiled>
s32 CachedInterpreter::EndBlock(PowerPC::PowerPCState& ppc_state,
                                const EndBlockOperands<profiled>& operands)
{
  ppc_state.pc = ppc_state.npc;
  ppc_state.downcount -= operands.downcount;
  PowerPC::UpdatePerformanceMonitor(operands.downcount, operands.num_load_stores,
                                    operands.num_fp_inst, ppc_state);
  if constexpr (profiled)
    JitBlock::ProfileData::EndProfiling(operands.profile_data, operands.downcount);
  return 0;
}

template <bool write_pc>
s32 CachedInterpreter::Interpret(PowerPC::PowerPCState& ppc_state,
                                 const InterpretOperands& operands)
{
  if constexpr (write_pc)
  {
    ppc_state.pc = operands.current_pc;
    ppc_state.npc = operands.current_pc + 4;
  }
  operands.func(operands.interpreter, operands.inst);
  return sizeof(AnyCallback) + sizeof(operands);
}

// An op JitArm64 compiles itself (JitTiming::CompilesFloatOp): its code sets FPRF and no other
// bit of FPSCR, but for the reciprocal estimates' (JitAsm.cpp): a zero's ZX and a negative root's
// VXSQRT, each with FX where it was not set. GenerateFrsqrte raises no VXSQRT at -2 and below,
// infinity aside. A NaN the op makes is the host's.
s32 CachedInterpreter::InterpretKeepingFPSCR(PowerPC::PowerPCState& ppc_state,
                                             const InterpretOperands& operands)
{
  const u32 before = ppc_state.fpscr.Hex;
  const auto& operand = ppc_state.ps[operands.inst.FB];
  const auto raises_root = [](double value) {
    return value < 0 && (value > -2 || std::isinf(value));
  };
  const bool root = raises_root(operand.PS0AsDouble()) ||
                    (operands.inst.OPCD == 4 && raises_root(operand.PS1AsDouble()));
  s_made_nan_is_the_hosts = true;
  operands.func(operands.interpreter, operands.inst);
  s_made_nan_is_the_hosts = false;
  const u32 after = ppc_state.fpscr.Hex;
  ppc_state.fpscr.Hex = (before & ~FPRF_MASK) | (after & FPRF_MASK);
  const bool estimate = operands.inst.SUBOP5 == 24 || operands.inst.SUBOP5 == 26;
  if (const u32 raised = after & ~before & (FPSCR_ZX | (root ? FPSCR_VXSQRT : 0));
      estimate && raised)
    ppc_state.fpscr.Hex |= FPSCR_FX | raised;
  return sizeof(AnyCallback) + sizeof(operands);
}

// An integer compare or record form JitArm64 compiles itself (JitTiming::CompareFieldOf): its
// field's SO bit is its LT bit.
s32 CachedInterpreter::InterpretWithCompareSO(PowerPC::PowerPCState& ppc_state,
                                              const InterpretWithCompareSOOperands& operands)
{
  operands.func(operands.interpreter, operands.inst);
  u64& field = ppc_state.cr.fields[operands.field];
  constexpr u64 lt = 1ULL << PowerPC::CR_EMU_LT_BIT, so = 1ULL << PowerPC::CR_EMU_SO_BIT;
  field = (field & lt) ? (field | so) : (field & ~so);
  return sizeof(AnyCallback) + sizeof(operands);
}

template <bool write_pc>
s32 CachedInterpreter::InterpretAndCheckExceptions(
    PowerPC::PowerPCState& ppc_state, const InterpretAndCheckExceptionsOperands& operands)
{
  if constexpr (write_pc)
  {
    ppc_state.pc = operands.current_pc;
    ppc_state.npc = operands.current_pc + 4;
  }
  operands.func(operands.interpreter, operands.inst);

  if ((ppc_state.Exceptions & (EXCEPTION_DSI | EXCEPTION_PROGRAM)) != 0)
  {
    ppc_state.pc = operands.current_pc;
    ppc_state.downcount -= operands.downcount;
    operands.power_pc.CheckExceptions();
    return 0;
  }
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::HLEFunction(PowerPC::PowerPCState& ppc_state,
                                   const HLEFunctionOperands& operands)
{
  const auto& [system, current_pc, hook_index] = operands;
  ppc_state.pc = current_pc;
  HLE::Execute(Core::CPUThreadGuard{system}, current_pc, hook_index);
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::WriteBrokenBlockNPC(PowerPC::PowerPCState& ppc_state,
                                           const WriteBrokenBlockNPCOperands& operands)
{
  const auto& [current_pc] = operands;
  ppc_state.npc = current_pc;
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::CheckFPU(PowerPC::PowerPCState& ppc_state, const CheckHaltOperands& operands)
{
  const auto& [power_pc, current_pc, downcount] = operands;
  if (!ppc_state.msr.FP)
  {
    ppc_state.pc = current_pc;
    ppc_state.downcount -= downcount;
    ppc_state.Exceptions |= EXCEPTION_FPU_UNAVAILABLE;
    power_pc.CheckExceptions();
    return 0;
  }
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::CheckBreakpoint(PowerPC::PowerPCState& ppc_state,
                                       const CheckHaltOperands& operands)
{
  const auto& [power_pc, current_pc, downcount] = operands;
  ppc_state.pc = current_pc;
  if (power_pc.CheckAndHandleBreakPoints())
  {
    // Accessing PowerPCState through power_pc instead of ppc_state produces better assembly.
    power_pc.GetPPCState().downcount -= downcount;
    return 0;
  }
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::CheckIdle(PowerPC::PowerPCState& ppc_state,
                                 const CheckIdleOperands& operands)
{
  const auto& [core_timing, idle_pc] = operands;
  if (ppc_state.npc == idle_pc)
    core_timing.Idle();
  return sizeof(AnyCallback) + sizeof(operands);
}

bool CachedInterpreter::HandleFunctionHooking(u32 address)
{
  // CachedInterpreter inherits from JitBase and is considered a JIT by relevant code.
  // (see JitInterface and how m_mode is set within PowerPC.cpp)
  const auto result = HLE::TryReplaceFunction(m_ppc_symbol_db, address, PowerPC::CoreMode::JIT);
  if (!result)
    return false;

  Write(HLEFunction, {m_system, address, result.hook_index});

  if (result.type != HLE::HookType::Replace)
    return false;

  js.downcountAmount += js.st.numCycles;
  WriteEndBlock();
  return true;
}

void CachedInterpreter::WriteEndBlock()
{
  if (IsProfilingEnabled())
  {
    Write(EndBlock<true>, {{js.downcountAmount, js.numLoadStoreInst, js.numFloatingPointInst},
                           js.curBlock->profile_data.get()});
  }
  else
  {
    Write(EndBlock<false>, {js.downcountAmount, js.numLoadStoreInst, js.numFloatingPointInst});
  }
}

bool CachedInterpreter::SetEmitterStateToFreeCodeRegion()
{
  const auto free = m_free_ranges.by_size_begin();
  if (free == m_free_ranges.by_size_end())
  {
    WARN_LOG_FMT(DYNA_REC, "Failed to find free memory region in code region.");
    return false;
  }
  SetCodePtr(free.from(), free.to());
  return true;
}

void CachedInterpreter::FreeRanges()
{
  for (const auto& [from, to] : m_block_cache.GetRangesToFree())
    m_free_ranges.insert(from, to);
  m_block_cache.ClearRangesToFree();
}

void CachedInterpreter::ResetFreeMemoryRanges()
{
  m_free_ranges.clear();
  m_free_ranges.insert(region, region + region_size);
}

void CachedInterpreter::Jit(u32 em_address)
{
  Jit(em_address, true);
}

void CachedInterpreter::Jit(u32 em_address, bool clear_cache_and_retry_on_failure)
{
  if (IsAlmostFull() || SConfig::GetInstance().bJITNoBlockCache)
  {
    ClearCache();
  }
  FreeRanges();

  const u32 nextPC =
      analyzer.Analyze(em_address, &code_block, &m_code_buffer, m_code_buffer.size());
  if (code_block.m_memory_exception)
  {
    // Address of instruction could not be translated
    m_ppc_state.npc = nextPC;
    m_ppc_state.Exceptions |= EXCEPTION_ISI;
    m_system.GetPowerPC().CheckExceptions();
    WARN_LOG_FMT(POWERPC, "ISI exception at {:#010x}", nextPC);
    return;
  }

  if (SetEmitterStateToFreeCodeRegion())
  {
    JitBlock* b = m_block_cache.AllocateBlock(em_address);
    b->normalEntry = b->near_begin = GetWritableCodePtr();

    if (DoJit(em_address, b, nextPC))
    {
      // Record what memory region was used so we know what to free if this block gets invalidated.
      b->near_end = GetWritableCodePtr();
      b->far_begin = b->far_end = nullptr;

      // Mark the memory region that this code block uses in the RangeSizeSet.
      if (b->near_begin != b->near_end)
        m_free_ranges.erase(b->near_begin, b->near_end);

      m_block_cache.FinalizeBlock(*b, jo.enableBlocklink, code_block, m_code_buffer);

#ifdef JIT_LOG_GENERATED_CODE
      LogGeneratedCode();
#endif

      return;
    }
  }

  if (clear_cache_and_retry_on_failure)
  {
    WARN_LOG_FMT(DYNA_REC, "flushing code caches, please report if this happens a lot");
    ClearCache();
    Jit(em_address, false);
    return;
  }

  PanicAlertFmtT("JIT failed to find code space after a cache clear. This should never happen. "
                 "Please report this incident on the bug tracker. Dolphin will now exit.");
  std::exit(-1);
}

bool CachedInterpreter::DoJit(u32 em_address, JitBlock* b, u32 nextPC)
{
  js.blockStart = em_address;
  js.firstFPInstructionFound = false;
  js.fifoBytesSinceCheck = 0;
  js.downcountAmount = 0;
  js.numLoadStoreInst = 0;
  js.numFloatingPointInst = 0;
  js.curBlock = b;

  auto& interpreter = m_system.GetInterpreter();
  auto& power_pc = m_system.GetPowerPC();
  auto& cpu = m_system.GetCPU();
  auto& breakpoints = power_pc.GetBreakPoints();

  if (IsProfilingEnabled())
    Write(StartProfiledBlock, {js.curBlock->profile_data.get()});

  for (u32 i = 0; i < code_block.m_num_instructions; i++)
  {
    PPCAnalyst::CodeOp& op = m_code_buffer[i];
    js.op = &op;

    js.compilerPC = op.address;
    js.instructionsLeft = (code_block.m_num_instructions - 1) - i;
    js.downcountAmount += op.opinfo->num_cycles;
    if (op.opinfo->flags & FL_LOADSTORE)
      ++js.numLoadStoreInst;
    if (op.opinfo->flags & FL_USE_FPU)
      ++js.numFloatingPointInst;

    if (HandleFunctionHooking(js.compilerPC))
      break;

    if (!op.skip)
    {
      if (IsDebuggingEnabled() && !cpu.IsStepping() &&
          breakpoints.IsAddressBreakPoint(js.compilerPC))
      {
        Write(CheckBreakpoint, {power_pc, js.compilerPC, js.downcountAmount});
      }
      if (!js.firstFPInstructionFound && (op.opinfo->flags & FL_USE_FPU) != 0)
      {
        Write(CheckFPU, {power_pc, js.compilerPC, js.downcountAmount});
        js.firstFPInstructionFound = true;
      }

      // A float op JitArm64 compiles itself, which checks for no exception of its own
      const bool jit_compiles_float =
          m_jit_timing && !op.canEndBlock &&
          (op.opinfo->type == OpType::DoubleFP || op.opinfo->type == OpType::SingleFP ||
           op.opinfo->type == OpType::PS) &&
          m_jit_timing->CompilesFloatOp(op);

      // Instruction may cause a DSI Exception or Program Exception.
      if ((jo.memcheck && (op.opinfo->flags & FL_LOADSTORE) != 0) ||
          (!op.canEndBlock && !jit_compiles_float && ShouldHandleFPExceptionForInstruction(&op)))
      {
        const InterpretAndCheckExceptionsOperands operands = {
            {interpreter, Interpreter::GetInterpreterOp(op.inst), js.compilerPC, op.inst},
            power_pc,
            js.downcountAmount};
        Write(op.canEndBlock ? CallbackCast(InterpretAndCheckExceptions<true>) :
                               CallbackCast(InterpretAndCheckExceptions<false>),
              operands);
      }
      else
      {
        const InterpretOperands operands = {interpreter, Interpreter::GetInterpreterOp(op.inst),
                                            js.compilerPC, op.inst};
        if (m_jit_timing && m_jit_timing->BatchesDcbxLoop(&op, CanMergeNextInstructions(2)))
        {
          const PPCAnalyst::CodeOp* next = &op + 1;
          Write(DcbxLoop, {operands, op.inst.RB,
                           static_cast<u32>(op.opinfo->num_cycles + next[0].opinfo->num_cycles +
                                            next[1].opinfo->num_cycles)});
        }
        else if (jit_compiles_float)
        {
          Write(InterpretKeepingFPSCR, operands);
        }
        else if (const int field = m_jit_timing && !op.canEndBlock ?
                                       m_jit_timing->CompareFieldOf(op) :
                                       -1;
                 field >= 0)
        {
          Write(InterpretWithCompareSO, {operands, static_cast<u32>(field)});
        }
        else
        {
          Write(op.canEndBlock ? CallbackCast(Interpret<true>) : CallbackCast(Interpret<false>),
                operands);
        }
      }

      // A `b` the analyzer followed: JitArm64 compiles it to no exit, and so not to an idle one
      // either. A bc that always branches it does exit at.
      const bool followed =
          m_jit_timing && op.canEndBlock && js.instructionsLeft > 0 && op.inst.OPCD == 18;
      const bool idle = op.branchIsIdleLoop && !followed;
      if (idle)
        Write(CheckIdle, {m_system.GetCoreTiming(), js.blockStart});
      const JitTiming::Exit exit_kind =
          m_jit_timing && op.canEndBlock ?
              (idle ? JitTiming::Exit::Exceptions : m_jit_timing->ExitAfter(op)) :
              JitTiming::Exit::Plain;
      if (exit_kind != JitTiming::Exit::Plain)
      {
        // JitArm64's FallBackToInterpreter goes on past an op that left npc at the next word
        const u32 next_pc = js.instructionsLeft == 0 ? 0 : op.address + 4;
        const EndBlockCheckExceptionsOperands operands = {
            {js.downcountAmount, js.numLoadStoreInst, js.numFloatingPointInst},
            m_system.GetPowerPC(),
            next_pc};
        Write(exit_kind == JitTiming::Exit::ExternalExceptions ?
                  CallbackCast(EndBlockCheckExceptions<true>) :
                  CallbackCast(EndBlockCheckExceptions<false>),
              operands);
      }
      else if (op.canEndBlock && m_jit_timing && js.instructionsLeft > 0)
      {
        // Not the block's last op: unless followed (a conditional branch, a trap), it leaves the
        // block only where it went elsewhere than the next word.
        if (!followed)
        {
          Write(EndBlockIfBranched,
                {{js.downcountAmount, js.numLoadStoreInst, js.numFloatingPointInst},
                 op.address + 4});
        }
      }
      else if (op.canEndBlock)
      {
        WriteEndBlock();
      }

      // The op after it skipped (no invalidation, and its cycles never charged)
      if (m_jit_timing && m_jit_timing->SkipsNextOp(&op, CanMergeNextInstructions(1)))
        i++;
    }
  }
  if (code_block.m_broken)
  {
    Write(WriteBrokenBlockNPC, {nextPC});
    WriteEndBlock();
  }

  if (HasWriteFailed())
  {
    WARN_LOG_FMT(DYNA_REC, "JIT ran out of space in code region during code generation.");
    return false;
  }
  return true;
}

void CachedInterpreter::EraseSingleBlock(const JitBlock& block)
{
  m_block_cache.EraseSingleBlock(block);
  FreeRanges();
}

std::vector<JitBase::MemoryStats> CachedInterpreter::GetMemoryStats() const
{
  return {{"free", m_free_ranges.get_stats()}};
}

std::size_t CachedInterpreter::DisassembleNearCode(const JitBlock& block,
                                                   std::ostream& stream) const
{
  return Disassemble(block, stream);
}

std::size_t CachedInterpreter::DisassembleFarCode(const JitBlock& block, std::ostream& stream) const
{
  stream << "N/A\n";
  return 0;
}

void CachedInterpreter::ClearCache()
{
  m_block_cache.Clear();
  m_block_cache.ClearRangesToFree();
  ClearCodeSpace();
  ResetFreeMemoryRanges();
  RefreshConfig();
  Host_JitCacheInvalidation();
}

void CachedInterpreter::LogGeneratedCode() const
{
  std::ostringstream stream;

  stream << "\nPPC Code Buffer:\n";
  for (const PPCAnalyst::CodeOp& op :
       std::span{m_code_buffer.data(), code_block.m_num_instructions})
  {
    fmt::print(stream, "0x{:08x}\t\t{}\n", op.address,
               Common::GekkoDisassembler::Disassemble(op.inst.hex, op.address));
  }

  stream << "\nHost Code:\n";
  Disassemble(*js.curBlock, stream);

  // TODO C++20: std::ostringstream::view()
  DEBUG_LOG_FMT(DYNA_REC, "{}", std::move(stream).str());
}
