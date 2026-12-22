// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

namespace PPCAnalyst
{
struct CodeOp;
}

// The Cached Interpreter's JIT-timed mode (CachedInterpreter::SetJitTiming; JitArm64's AOT interp,
// retro-trainer HH-34): what a JIT makes of a block's ops, asked of the JIT itself, from the
// predicates its own compile asks, so the interpreter charges each block as the JIT's AOT form
// charges it and leaves the FPSCR, CR and stored floats its code leaves (retro-trainer RT-123).
// That form keeps the gather pipe optimization off (MMU::SetAotForm), whose batched flushes and
// mid-block exception checks nothing here models: both write the pipe through MMIO.
class JitTiming
{
public:
  enum class Exit
  {
    Plain,
    Exceptions,          // every pending exception is taken first (WriteExceptionExit)
    ExternalExceptions,  // the external ones only
  };

  // How the JIT leaves a block after `op`, which can end it.
  virtual Exit ExitAfter(const PPCAnalyst::CodeOp& op) const = 0;
  // Whether the JIT runs ops[0], ops[1] and ops[2] (a dcbx, an addi and a bdnz) as one batched
  // loop; `can_merge` is CanMergeNextInstructions(2) where ops[0] stands.
  virtual bool BatchesDcbxLoop(const PPCAnalyst::CodeOp* ops, bool can_merge) const = 0;
  // Whether the JIT skips ops[1] (a dcbst of the line the dcbt ops[0] names); `can_merge` is
  // CanMergeNextInstructions(1) where ops[0] stands.
  virtual bool SkipsNextOp(const PPCAnalyst::CodeOp* ops, bool can_merge) const = 0;
  // Whether the JIT compiles `op`, a floating-point or paired-single op that is not one of the
  // FPSCR's own (OpType DoubleFP, SingleFP or PS), itself, never falling back to the
  // interpreter: its code then changes nothing of FPSCR but FPRF (and, for the reciprocal
  // estimates, ZX and VXSQRT), where Interpreter's also sets the other exception, FR and FI bits.
  virtual bool CompilesFloatOp(const PPCAnalyst::CodeOp& op) const = 0;
  // The CR field (0 to 7) that `op`, an integer compare or record form the JIT compiles itself,
  // leaves with its SO bit equal to its LT bit (JitArm64 stores the 64-bit difference or the
  // sign-extended result, never XER.SO, which Interpreter's copy); -1 for every other op.
  virtual int CompareFieldOf(const PPCAnalyst::CodeOp& op) const = 0;
  // Whether the JIT compiles psq_st itself: a float store then converts a register it does not
  // hold as singles by FCVT, under the rounding mode, where Interpreter's truncates.
  virtual bool RoundsPairedFloatStores() const = 0;
  // Whether the JIT compiles fabs, fneg, fnabs, ps_abs, ps_neg and ps_nabs (without the record
  // bit) itself, as the host's FABS and FNEG, where Interpreter's change the sign bit.
  virtual bool SignOpsByHostInstruction() const = 0;

protected:
  ~JitTiming() = default;
};
