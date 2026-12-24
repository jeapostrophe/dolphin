// Copyright 2014 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "Common/Arm64Emitter.h"
#include "Common/RangeSizeSet.h"

#include "Core/PowerPC/CachedInterpreter/JitTiming.h"
#include "Core/PowerPC/JitArm64/JitArm64Cache.h"
#include "Core/PowerPC/JitArm64/JitArm64_Aot.h"
#include "Core/PowerPC/JitArm64/JitArm64_RegCache.h"
#include "Core/PowerPC/JitArmCommon/BackPatch.h"
#include "Core/PowerPC/JitCommon/ConstantPropagation.h"
#include "Core/PowerPC/JitCommon/JitAsmCommon.h"
#include "Core/PowerPC/JitCommon/JitBase.h"
#include "Core/PowerPC/PPCAnalyst.h"

class CachedInterpreter;
class HostDisassembler;

class JitArm64 : public JitBase,
                 public Arm64Gen::ARM64CodeBlock,
                 public CommonAsmRoutinesBase,
                 public JitTiming
{
public:
  explicit JitArm64(Core::System& system);
  JitArm64(const JitArm64&) = delete;
  JitArm64(JitArm64&&) = delete;
  JitArm64& operator=(const JitArm64&) = delete;
  JitArm64& operator=(JitArm64&&) = delete;
  ~JitArm64() override;

  void Init() override;
  void Shutdown() override;

  JitCommon::ConstantPropagation& GetConstantPropagation() { return m_constant_propagation; }

  JitBaseBlockCache* GetBlockCache() override { return &blocks; }
  bool IsInCodeSpace(const u8* ptr) const { return IsInSpace(ptr); }
  bool HandleFault(uintptr_t access_address, SContext* ctx) override;
  void DoBacktrace(uintptr_t access_address, SContext* ctx);
  bool HandleFastmemFault(SContext* ctx);

  void ClearCache() override;
  // The AOT form's link table (JitArm64_Aot.cpp, "Links"): a block about to be destroyed is no
  // longer the target of the exits that name it.
  void AotUnlink(const JitBlock& block);

  CommonAsmRoutinesBase* GetAsmRoutines() override { return this; }
  void Run() override;
  void SingleStep() override;

  void Jit(u32 em_address) override;
  void Jit(u32 em_address, bool clear_cache_and_retry_on_failure);

  void EraseSingleBlock(const JitBlock& block) override;
  std::vector<MemoryStats> GetMemoryStats() const override;

  std::size_t DisassembleNearCode(const JitBlock& block, std::ostream& stream) const override;
  std::size_t DisassembleFarCode(const JitBlock& block, std::ostream& stream) const override;

  const char* GetName() const override { return "JITARM64"; }

  // OPCODES
  using Instruction = void (JitArm64::*)(UGeckoInstruction);
  void FallBackToInterpreter(UGeckoInstruction inst);
  void DoNothing(UGeckoInstruction inst);
  void HLEFunction(u32 hook_index);

  void DynaRunTable4(UGeckoInstruction inst);
  void DynaRunTable19(UGeckoInstruction inst);
  void DynaRunTable31(UGeckoInstruction inst);
  void DynaRunTable59(UGeckoInstruction inst);
  void DynaRunTable63(UGeckoInstruction inst);

  // Force break
  void Break(UGeckoInstruction inst);

  // Branch
  void sc(UGeckoInstruction inst);
  void rfi(UGeckoInstruction inst);
  void bx(UGeckoInstruction inst);
  void bcx(UGeckoInstruction inst);
  void bcctrx(UGeckoInstruction inst);
  void bclrx(UGeckoInstruction inst);

  // Integer
  void arith_imm(UGeckoInstruction inst);
  void boolX(UGeckoInstruction inst);
  void addx(UGeckoInstruction inst);
  void addix(UGeckoInstruction inst);
  void extsXx(UGeckoInstruction inst);
  void cntlzwx(UGeckoInstruction inst);
  void negx(UGeckoInstruction inst);
  void cmp(UGeckoInstruction inst);
  void cmpl(UGeckoInstruction inst);
  void cmpi(UGeckoInstruction inst);
  void cmpli(UGeckoInstruction inst);
  void rlwinmx(UGeckoInstruction inst);
  void rlwnmx(UGeckoInstruction inst);
  void srawix(UGeckoInstruction inst);
  void mullwx(UGeckoInstruction inst);
  void mulhwx(UGeckoInstruction inst);
  void mulhwux(UGeckoInstruction inst);
  void addic(UGeckoInstruction inst);
  void mulli(UGeckoInstruction inst);
  void addzex(UGeckoInstruction inst);
  void divwx(UGeckoInstruction inst);
  void subfx(UGeckoInstruction inst);
  void addcx(UGeckoInstruction inst);
  void slwx(UGeckoInstruction inst);
  void srwx(UGeckoInstruction inst);
  void srawx(UGeckoInstruction inst);
  void rlwimix(UGeckoInstruction inst);
  void subfex(UGeckoInstruction inst);
  void subfzex(UGeckoInstruction inst);
  void subfic(UGeckoInstruction inst);
  void addex(UGeckoInstruction inst);
  void divwux(UGeckoInstruction inst);

  // System Registers
  void mtmsr(UGeckoInstruction inst);
  void mfmsr(UGeckoInstruction inst);
  void mcrf(UGeckoInstruction inst);
  void mcrxr(UGeckoInstruction inst);
  void mfsr(UGeckoInstruction inst);
  void mfsrin(UGeckoInstruction inst);
  void twx(UGeckoInstruction inst);
  void mfspr(UGeckoInstruction inst);
  void mftb(UGeckoInstruction inst);
  void mtspr(UGeckoInstruction inst);
  void crXXX(UGeckoInstruction inst);
  void mfcr(UGeckoInstruction inst);
  void mtcrf(UGeckoInstruction inst);
  void mcrfs(UGeckoInstruction inst);
  void mffsx(UGeckoInstruction inst);
  void mtfsb0x(UGeckoInstruction inst);
  void mtfsb1x(UGeckoInstruction inst);
  void mtfsfix(UGeckoInstruction inst);
  void mtfsfx(UGeckoInstruction inst);

  // LoadStore
  void lXX(UGeckoInstruction inst);
  void stX(UGeckoInstruction inst);
  void lmw(UGeckoInstruction inst);
  void stmw(UGeckoInstruction inst);
  void dcbx(UGeckoInstruction inst);
  void dcbt(UGeckoInstruction inst);
  void dcbz(UGeckoInstruction inst);
  void eieio(UGeckoInstruction inst);

  // LoadStore floating point
  void lfXX(UGeckoInstruction inst);
  void stfXX(UGeckoInstruction inst);

  // Floating point
  void fp_arith(UGeckoInstruction inst);
  void fp_logic(UGeckoInstruction inst);
  void fselx(UGeckoInstruction inst);
  void fcmpX(UGeckoInstruction inst);
  void frspx(UGeckoInstruction inst);
  void fctiwx(UGeckoInstruction inst);
  void fresx(UGeckoInstruction inst);
  void frsqrtex(UGeckoInstruction inst);

  // Paired
  void ps_mergeXX(UGeckoInstruction inst);
  void ps_arith(UGeckoInstruction inst);
  void ps_sel(UGeckoInstruction inst);
  void ps_sumX(UGeckoInstruction inst);
  void ps_res(UGeckoInstruction inst);
  void ps_rsqrte(UGeckoInstruction inst);
  void ps_cmpXX(UGeckoInstruction inst);

  // Loadstore paired
  void psq_lXX(UGeckoInstruction inst);
  void psq_stXX(UGeckoInstruction inst);

  void ConvertDoubleToSingleLower(size_t guest_reg, Arm64Gen::ARM64Reg dest_reg,
                                  Arm64Gen::ARM64Reg src_reg);
  void ConvertDoubleToSinglePair(size_t guest_reg, Arm64Gen::ARM64Reg dest_reg,
                                 Arm64Gen::ARM64Reg src_reg);
  void ConvertSingleToDoubleLower(size_t guest_reg, Arm64Gen::ARM64Reg dest_reg,
                                  Arm64Gen::ARM64Reg src_reg,
                                  Arm64Gen::ARM64Reg scratch_reg = Arm64Gen::ARM64Reg::INVALID_REG);
  void ConvertSingleToDoublePair(size_t guest_reg, Arm64Gen::ARM64Reg dest_reg,
                                 Arm64Gen::ARM64Reg src_reg,
                                 Arm64Gen::ARM64Reg scratch_reg = Arm64Gen::ARM64Reg::INVALID_REG);

  void FloatCompare(UGeckoInstruction inst, bool upper = false);

  bool IsFPRStoreSafe(size_t guest_reg) const;

  void rlwinmx_internal(UGeckoInstruction inst, u32 sh);

  // Whether this is the form of an image made from the disc (JitArm64_AotForm.cpp): the rest of these
  // are of it alone.
  bool AotDiscForm() const { return m_aot && m_aot->from_disc; }

  // Whether the register cache must leave `reg` alone: it is a HostBase's, the cycle count's or the
  // home of a guest register
  bool HoldsRegister(Arm64Gen::ARM64Reg reg) const
  {
    return AotDiscForm() &&
           (DecodeReg(reg) == DecodeReg(CYCLES) ||
            std::ranges::any_of(
                HOMES, [reg](const Home& h) { return DecodeReg(h.host) == DecodeReg(reg); }) ||
            std::ranges::any_of(m_host_bases, [reg](const HostBase& b) {
              return DecodeReg(b.host) == DecodeReg(reg);
            }));
  }

  // An image from the disc: PowerPCState's downcount, while its code runs (JitArm64_AotForm.cpp,
  // "The cycle count")
  static constexpr Arm64Gen::ARM64Reg CYCLES = Arm64Gen::ARM64Reg::W24;
  // And the guest registers that stay in one of the host's all the while ("The registers kept"
  // there): by their place in PowerPCState, the host register, and whether it is a CR field
  struct Home
  {
    u32 guest;  // a GPR, or a CR field
    bool is_cr;
    Arm64Gen::ARM64Reg host;
  };
  static constexpr std::array<Home, 5> HOMES{
      {{0, true, Arm64Gen::ARM64Reg::X23},
       {0, false, Arm64Gen::ARM64Reg::W22},
       {3, false, Arm64Gen::ARM64Reg::W21},
       {4, false, Arm64Gen::ARM64Reg::W20},
       {5, false, Arm64Gen::ARM64Reg::W19}}};
  void AotStoreHomes();
  void AotLoadHomes();
  // The count: CYCLES, or downcount loaded into `temp`; and `count` put back there
  Arm64Gen::ARM64Reg LoadDowncount(Arm64Gen::ARM64Reg temp);
  void StoreDowncount(Arm64Gen::ARM64Reg count);
  void AotStoreCycles();
  void AotLoadCycles();
  // Hides the emitter's: every call of C++ made by this name has the count stored before it and
  // loaded after it. (A BLR to C++ does not; nor does the emitter's own, for a callee that neither
  // reads nor changes the count.)
  template <typename Function, typename... Args>
  void ABI_CallFunction(Function func, Args... args)
  {
    AotStoreCycles();
    ARM64XEmitter::ABI_CallFunction(func, args...);
    AotLoadCycles();
  }

protected:
  struct FastmemArea
  {
    const u8* fast_access_code;
    const u8* slow_access_code;
  };

  void SetBlockLinkingEnabled(bool enabled);
  void SetOptimizationEnabled(bool enabled);

  void CompileInstruction(PPCAnalyst::CodeOp& op);

  bool HandleFunctionHooking(u32 address);

  // Simple functions to switch between near and far code emitting. A block's code in the AOT form
  // is one range: in an image from the disc its far code follows its near code (DoJitInOneRange);
  // elsewhere what would go there is emitted inline and branched over.
  void SwitchToFarCode()
  {
    if (m_aot && !m_aot->far_follows)
    {
      m_aot_far_skip = B();
      m_in_far_code = true;
      return;
    }
    m_near_code = GetWritableCodePtr();
    m_near_code_end = GetWritableCodeEnd();
    m_near_code_write_failed = HasWriteFailed();
    SetCodePtrUnsafe(m_far_code.GetWritableCodePtr(), m_far_code.GetWritableCodeEnd(),
                     m_far_code.HasWriteFailed());
    if (!m_aot)
      AlignCode16();
    m_in_far_code = true;
  }

  void SwitchToNearCode()
  {
    if (m_aot && !m_aot->far_follows)
    {
      SetJumpTarget(m_aot_far_skip);
      m_in_far_code = false;
      return;
    }
    m_far_code.SetCodePtrUnsafe(GetWritableCodePtr(), GetWritableCodeEnd(), HasWriteFailed());
    SetCodePtrUnsafe(m_near_code, m_near_code_end, m_near_code_write_failed);
    m_in_far_code = false;
  }

  bool IsInFarCode() const { return m_in_far_code; }

  // Dump a memory range of code
  void DumpCode(const u8* start, const u8* end);

  // This enum is used for selecting an implementation of EmitBackpatchRoutine.
  enum class MemAccessMode
  {
    // Always calls the slow C++ code. For performance reasons, should generally only be used if
    // the guest address is known in advance and IsOptimizableRAMAddress returns false for it.
    AlwaysSlowAccess,
    // Only emits fast access code. Must only be used if the guest address is known in advance
    // and IsOptimizableRAMAddress returns true for it, otherwise Dolphin will likely crash!
    AlwaysFastAccess,
    // Best in most cases. If backpatching is possible (!emitting_routine && jo.fastmem):
    // Tries to run fast access code, and if that fails, uses backpatching to replace the code
    // with a call to the slow C++ code. Otherwise: Checks whether the fast access code will work,
    // then branches to either the fast access code or the slow C++ code.
    Auto,
  };

  // This is the core routine for accessing emulated memory, with support for
  // many different kinds of loads and stores as well as fastmem/backpatching.
  //
  // Registers used:
  //
  //                 addr     scratch
  // Store:          X2       X1
  // Load:           X1
  // Zero 256:       X1       X30
  // Store float:    X2       Q0
  // Load float:     X1
  //
  // If mode == AlwaysFastAccess, the addr argument can be any register.
  // Otherwise it must be the register listed in the table above.
  //
  // Additional scratch registers are used in the following situations:
  //
  // emitting_routine && mode == Auto:                                            X0
  // emitting_routine && mode == Auto && !(flags & BackPatchInfo::FLAG_STORE):    X3
  // emitting_routine && mode != AlwaysSlowAccess && !jo.fastmem:                 X3
  // mode != AlwaysSlowAccess && !jo.fastmem:                                     X0
  // !emitting_routine && mode != AlwaysFastAccess && jo.memcheck &&
  //         (flags & BackPatchInfo::FLAG_LOAD):                                  X0
  // !emitting_routine && mode != AlwaysSlowAccess && !jo.fastmem:                X30
  // !emitting_routine && mode == Auto && jo.fastmem:                             X30
  //
  // Furthermore:
  // - Any callee-saved register which isn't marked in gprs_to_push/fprs_to_push may be
  //   clobbered if mode != AlwaysFastAccess.
  // - If !emitting_routine && mode != AlwaysFastAccess && jo.memcheck, X30 must not
  //   contain a guest register.
  void EmitBackpatchRoutine(u32 flags, MemAccessMode mode, Arm64Gen::ARM64Reg RS,
                            Arm64Gen::ARM64Reg addr, BitSet32 gprs_to_push = BitSet32(0),
                            BitSet32 fprs_to_push = BitSet32(0), bool emitting_routine = false);

  // temp_gpr must be a valid register, but temp_fpr can be INVALID_REG.
  void FlushPPCStateBeforeSlowAccess(Arm64Gen::ARM64Reg temp_gpr, Arm64Gen::ARM64Reg temp_fpr);

  // Loadstore routines
  void SafeLoadToReg(u32 dest, s32 addr, s32 offsetReg, u32 flags, s32 offset, bool update);
  void SafeStoreFromReg(s32 dest, u32 value, s32 regOffset, u32 flags, s32 offset, bool update);
  // If lookup succeeds, writes upper 15 bits of physical address to addr_out. If not,
  // jumps to the returned FixupBranch. Clobbers tmp and the 17 lower bits of addr_out.
  Arm64Gen::FixupBranch BATAddressLookup(Arm64Gen::ARM64Reg addr_out, Arm64Gen::ARM64Reg addr_in,
                                         Arm64Gen::ARM64Reg tmp, const void* bat_table);
  Arm64Gen::FixupBranch CheckIfSafeAddress(Arm64Gen::ARM64Reg addr, Arm64Gen::ARM64Reg tmp1,
                                           Arm64Gen::ARM64Reg tmp2);

  bool DoJit(u32 em_address, JitBlock* b, u32 nextPC);

  // The AOT form (JitArm64_Aot.h, JitArm64_Aot.cpp; retro-trainer HH-34)
  // JitTiming, for the Cached Interpreter that runs the AOT interp's misses; dcbx and dcbt ask
  // the last two too.
  Exit ExitAfter(const PPCAnalyst::CodeOp& op) const override;
  bool BatchesDcbxLoop(const PPCAnalyst::CodeOp* ops, bool can_merge) const override;
  bool SkipsNextOp(const PPCAnalyst::CodeOp* ops, bool can_merge) const override;
  bool CompilesFloatOp(const PPCAnalyst::CodeOp& op) const override;
  int CompareFieldOf(const PPCAnalyst::CodeOp& op) const override;
  bool RoundsPairedFloatStores() const override;
  bool SignOpsByHostInstruction() const override;
  bool DcbxFallsBack() const;
  // The handler this JIT's tables give `inst`.
  static Instruction OpHandler(UGeckoInstruction inst);

  struct AotRoutine
  {
    const char* name;
    const u8* JitArm64::* member;
  };
  using AotQuantizedTable = const u8** JitArm64::*;
  static std::span<const AotRoutine> AotRoutines();
  static std::span<const AotQuantizedTable> AotQuantizedTables();
  void AllocCodeRegions(bool executable);
  void AotInit();
  void AotRegisterImports();
  void AotFillImportTable();
  void AotRegisterRoutines();
  void AotBindRoutines(const u8* code, const u32* entries);
  void AotRoutinesGenerated(const u8* begin, const u8* end);
  u64 AotImportsHash() const;
  u64 AotAbiHash() const;
  bool AotHeader(u8* out, u32 version, u32 nblocks, u32 code_size, const u8* core_uuid) const;
  bool AotSameForm(const u8* got_bytes) const;
  bool AotSeedLinks(const std::string& from, std::string* why);
  bool AotOpenImage(const std::string& path, std::string* why);
  void AotStartInterpreter();
  void AotMiss(u32 em_address);
  void AotLogBlock(const JitBlock& b);
  // Links: the slot of the exits to `destination` under the current feature flags (shape assigns
  // one and logs it; emit has them from the log), and a block's slot pointed at it once installed.
  u32 AotLinkSlot(u32 destination);
  bool AotSkipWait(u32 destination);  // whether it emitted a skip
  // Facts (JitArm64_Aot.cpp): a compile asks each through AotFact in every mode; AotFactLive is
  // the one place each is answered from the machine's state, and AotFactsHold asks it again when
  // a load installs an image's block at `ea`.
  bool AotFact(JitArm64Aot::Fact kind, u32 a, u32 b);
  bool AotFactLive(JitArm64Aot::Fact kind, u32 a, u32 b, u32 ea) const;
  bool AotFactsHold(std::span<const u32> facts, u32 ea) const;
  bool IsOptimizableRAMAddress(u32 address, u32 access_size);
  // Whether the block code_block holds, at `ea`, may assume its one GQR is 0 (checked at its start)
  bool AssumesNoPairedQuantize(u32 ea) const;
  void AotLink(const JitBlock& block);
  void AotLoadLinkSlot(u32 k);
  void AotLogBlock(u64 key);
  void AotStartUnit();  // before each compile of a block: nothing noted of it yet
  // The key of an exit to `destination` from the code being compiled, and of an installed block.
  u64 AotLinkKey(u32 destination) const;
  u64 AotBlockKey(const JitBlock& block) const;
  // The next slot for `key`; false when the table is full or holds it already.
  bool AotAddLink(u64 key);
  // Link k's stub's code at `at` (LINK_STUB_SIZE bytes; the caller makes it executable).
  void AotEmitLinkStub(u8* at, u32 k);
  const u8* AotLinkStub(u32 k) const;
  std::vector<u32> AotBlockHooks() const;
  void AotDumpCode(const char* what, const u8* code, size_t len);
  void AotReport();
  void AotShutdown();
  bool AotSelfTest(std::string* why);
  [[noreturn]] void AotEmit();
  // The image of `code` (the routines, then the blocks; the links' stubs are
  // added here, but for an image from the disc) and of
  // `records`, `nblocks` blocks of the format `version`: its meta; and its two files, written.
  std::vector<u8> AotImageMeta(std::vector<u8>* code, u32 version, u32 nblocks,
                               const std::vector<u32>& records);
  void AotWriteImage(const std::vector<u8>& code, const std::vector<u8>& meta);

  // Modules (JitArm64_AotModules.cpp). In the compiler: `rd` = a guest address the code names by
  // where it is (a PC, a branch's target), from the module's base where it moves with it;
  // (`leaves`: the guest may run from there, so an emit from the disc compiles that block too)
  void GuestAddress2R(Arm64Gen::ARM64Reg rd, u32 address, bool leaves = true);
  void AotLeaves(u32 address);
  void AotModuleAddress(Arm64Gen::ARM64Reg rd, u32 module, u32 offset);
  // the offset of an address inside the module being compiled;
  std::optional<u32> AotUnitOffset(u32 address) const;
  // whether the op there has an immediate that moves with the base; that immediate of the op being
  // compiled in `rd`, sign-extended or (`shifted`) in the upper half, false where it has none;
  bool AotHasRelocatedHalf(u32 address) const;
  bool AotLoadHalf(Arm64Gen::ARM64Reg rd, bool shifted);
  // and what the compiler has no base-relative code for: the emit writes no image.
  void AotUnhandled(u32 address, const char* what);
  // At run time: the image's block of `key` at `em_address` when its words, hooks and facts are
  // there, installed (a block of module `module`, or -1, loaded at `base`);
  bool AotTryInstall(u32 em_address, u64 key, s32 module, u32 base);
  bool AotInstall(u32 em_address, u32 code_offset, std::span<const u32> facts, s32 module,
                  u32 base);
  // the module whose words are around `em_address`, found by content, its base set, its block there
  // installed; no module placed any more.
  bool AotFindModule(u32 em_address);
  // one module's base, its blocks installed at another one dropped; false once it flips between
  // bases;
  bool AotPlaceModule(u32 module, u32 base);
  void AotForgetModules();
  // The records of an image made from the disc, after its links; the word its code files hold at an
  // address, with `module` (or -1) at `base`.
  bool AotReadDiscRecords(const u32* words, const u32* end, u32 nblocks, std::string* why);
  std::optional<u32> AotFileWord(u32 address, s32 module, u32 base) const;
  // The RAM `em_address` is in and its offset there, or none; whether a module's text is at `base`.
  std::span<const u8> AotLiveRam(u32 em_address, u32* at);
  bool AotModuleIsAt(const JitArm64Aot::Module& m, u32 base);
  // Code held once ("The shared code"): at a site, the call, for a tail with the guest address the
  // block leaves for; the code just emitted at `begin`, taken out of the block for the last call;
  // and a tail whole: DISPATCHER_PC = `destination`, then what `emit` emits, which does not come
  // back.
  void AotCallShared(std::optional<u32> destination = std::nullopt);
  void AotTakeShared(const u8* begin);
  void AotShareTail(u32 destination, const std::function<void()>& emit);
  // What `emit` emits, in the far code whether or not that is where the code is now
  void InFarCode(const std::function<void()>& emit);
  // DoJit twice, for one range: the near code, then the far code.
  bool DoJitInOneRange(u32 em_address, JitBlock* b, u32 nextPC);
  // The exit to `destination`, once the cycles are charged and the flags say whether time is left
  // ("Exits"); with `pushed` (AotPushReturn's), a call that returns to `return_address`.
  void AotWriteLinkedExit(u32 destination, u8* pushed = nullptr, u32 return_address = 0);
  // The return stack ("Returns"): a call's entry, keeping the flags, `reg` holding the guest
  // address or INVALID_REG; the code after the call is where it returns to.
  u8* AotPushReturn(u32 return_address, Arm64Gen::ARM64Reg reg);
  void AotReturnsHere(u8* pushed, u32 return_address);
  // Before each entry is pushed: empties a stack that is full. Keeps the flags, and all but `temp`.
  void AotKeepStackShallow(Arm64Gen::ARM64Reg temp);
  // Compiles the block at `ea` for an image from the disc and takes it out of the code space; false
  // where it did not compile.
  bool AotCompileUnit(u32 ea, JitArm64Aot::Compiled* out);
  [[noreturn]] void AotEmitDisc();
  [[noreturn]] void AotCheck();
  // Space for a table of 8 quantized routines, `which` of AotQuantizedTables(): in the code, or for
  // the AOT form data outside it, so the code holds no address.
  const u8** QuantizedTable(int which);

  std::unique_ptr<JitArm64Aot::State> m_aot;
  std::unique_ptr<CachedInterpreter> m_aot_ci;
  bool m_aot_refused = false;
  JitBlock* m_aot_last_block = nullptr;
  Arm64Gen::FixupBranch m_aot_far_skip;

  // An image from the disc: accesses at offsets [low, end) from one guest register, which no op
  // between them writes, go through `host`: the host address of the register's value plus `low`, or
  // 0 where that window is not all in one page of plain RAM (JitArm64_AotForm.cpp, "Page
  // lookups").
  struct HostBase
  {
    Arm64Gen::ARM64Reg host;  // kept out of the register cache (Arm64GPRCache::GetAllocationOrder)
    int guest = -1;           // none while -1
    s32 low = 0, end = 0;
    u32 last = 0;  // the op, by index, that uses it last
  };
  std::array<HostBase, 2> m_host_bases{{{Arm64Gen::ARM64Reg::X27}, {Arm64Gen::ARM64Reg::X25}}};
  // How the address of the access being compiled was made: addr = R(guest) + offset, by the code in
  // [begin, end). Or, for an op that leaves that address in the guest register: what it is an offset
  // of 0 from then
  struct GuestOffset
  {
    const u8* begin = nullptr;
    const u8* end = nullptr;
    Arm64Gen::ARM64Reg addr = Arm64Gen::ARM64Reg::INVALID_REG;
    Arm64Gen::ARM64Reg base = Arm64Gen::ARM64Reg::INVALID_REG;
    int guest = -1;
    s32 offset = 0;
    bool update = false;
  } m_guest_offset;
  // Emits that (ADDI2R, with its `scratch`), and notes it for the access
  void AddressFromGuest(Arm64Gen::ARM64Reg addr, u32 guest, s32 offset, bool update,
                        Arm64Gen::ARM64Reg scratch = Arm64Gen::ARM64Reg::INVALID_REG);
  // The base that serves the `size` bytes there, or null; one for them and the accesses after them,
  // or null where those are few.
  const HostBase* FindHostBase(const GuestOffset& from, s32 size) const;
  HostBase* MakeHostBase(const GuestOffset& from, s32 size);
  // `base`'s register, after the access that made it, at `offset` from the guest register: its
  // page's host address is in X30, and its place in the page in X0
  void EmitHostBase(const HostBase& base, s32 offset);
  void AccessThroughBase(const HostBase& base, u32 flags, Arm64Gen::ARM64Reg RS, s32 offset);
  // In a store's shared slow path: a store to the gather pipe that does not fill it is made here, and
  // returns; any other goes on
  void AotStoreToGatherPipe(u32 flags, Arm64Gen::ARM64Reg RS, Arm64Gen::ARM64Reg addr);
  // The float status (JitArm64_AotForm.cpp, "The float status"): leaves `reg`, and has an op look
  void AotLeaveFPRF(bool single, Arm64Gen::ARM64Reg reg, bool upper);
  void AotSettleFPRF();
  // After each op: the bases it was the last to use. And all of them: what is mapped may change
  void EndHostBases();
  void ForgetHostBases();

  void Trace();

  // Finds a free memory region and sets the near and far code emitters to point at that region.
  // On success, returns the index of the memory region (either 0 or 1).
  // If either near code or far code is full, returns std::nullopt.
  std::optional<size_t> SetEmitterStateToFreeCodeRegion();

  void DoDownCount();
  void Cleanup();
  void ResetStack(Arm64Gen::ARM64Reg temp = Arm64Gen::ARM64Reg::X0);

  void FreeRanges();
  void GenerateAsmAndResetFreeMemoryRanges();
  void ResetFreeMemoryRanges(size_t routines_near_size, size_t routines_far_size);

  void IntializeSpeculativeConstants();

  void LogGeneratedCode() const;

  // AsmRoutines
  void GenerateAsm();
  void GenerateCommonAsm();
  void GenerateFres();
  void GenerateFrsqrte();
  void GenerateConvertDoubleToSingle();
  void GenerateConvertSingleToDouble();
  void GenerateFPRF(bool single);
  void GenerateFmaddsEft();
  void GeneratePsMaddEft();
  void GenerateQuantizedLoads();
  void GenerateQuantizedStores();

  void EmitUpdateMembase();
  void MSRUpdated(u32 msr);
  void MSRUpdated(Arm64Gen::ARM64Reg msr);

  // Branch Watch
  template <bool condition>
  void WriteBranchWatch(u32 origin, u32 destination, UGeckoInstruction inst,
                        BitSet32 gpr_caller_save, BitSet32 fpr_caller_save);
  void WriteBranchWatchDestInRegister(u32 origin, Arm64Gen::ARM64Reg destination,
                                      UGeckoInstruction inst, BitSet32 gpr_caller_save,
                                      BitSet32 fpr_caller_save);

  // Exits
  void
  WriteExit(u32 destination, bool LK = false, u32 exit_address_after_return = 0,
            Arm64Gen::ARM64Reg exit_address_after_return_reg = Arm64Gen::ARM64Reg::INVALID_REG);
  void
  WriteExit(Arm64Gen::ARM64Reg dest, bool LK = false, u32 exit_address_after_return = 0,
            Arm64Gen::ARM64Reg exit_address_after_return_reg = Arm64Gen::ARM64Reg::INVALID_REG);
  void WriteExceptionExit(u32 destination, bool only_external = false,
                          bool always_exception = false);
  void WriteExceptionExit(Arm64Gen::ARM64Reg dest, bool only_external = false,
                          bool always_exception = false);
  void WriteConditionalExceptionExit(int exception, u64 increment_sp_on_exit = 0);
  void WriteConditionalExceptionExit(int exception, Arm64Gen::ARM64Reg temp_gpr,
                                     Arm64Gen::ARM64Reg temp_fpr = Arm64Gen::ARM64Reg::INVALID_REG,
                                     u64 increment_sp_on_exit = 0);
  void
  FakeLKExit(u32 exit_address_after_return,
             Arm64Gen::ARM64Reg exit_address_after_return_reg = Arm64Gen::ARM64Reg::INVALID_REG);
  void WriteBLRExit(Arm64Gen::ARM64Reg dest);

  void GetCRFieldBit(int field, int bit, Arm64Gen::ARM64Reg out);
  // This assumes that all bits except for bit 0 (LSB) are set to 0. But if bits_1_to_31_are_set
  // equals true, it instead assumes that all of bits 1 to 31 are set.
  void SetCRFieldBit(int field, int bit, Arm64Gen::ARM64Reg in, bool negate = false,
                     bool bits_1_to_31_are_set = false);
  void ClearCRFieldBit(int field, int bit);
  void SetCRFieldBit(int field, int bit);
  void FixGTBeforeSettingCRFieldBit(Arm64Gen::ARM64Reg reg);
  Arm64Gen::FixupBranch JumpIfCRFieldBit(int field, int bit, bool jump_if_set);

  void UpdateFPExceptionSummary(Arm64Gen::ARM64Reg fpscr);
  void UpdateRoundingMode();

  void ComputeRC0(Arm64Gen::ARM64Reg reg);
  void ComputeRC0(u32 imm);
  void GenerateConstantOverflow(bool overflow);
  void ComputeCarry(Arm64Gen::ARM64Reg reg);  // reg must contain 0 or 1
  void ComputeCarry(bool carry);
  void ComputeCarry();
  void LoadCarry();
  void FlushCarry();

  void reg_imm(u32 d, u32 a, u32 value,
               void (ARM64XEmitter::*op)(Arm64Gen::ARM64Reg, Arm64Gen::ARM64Reg, u64,
                                         Arm64Gen::ARM64Reg),
               bool Rc = false);
  bool MultiplyImmediate(u32 imm, int a, int d, bool rc);

  // FPRF from `reg`'s value; `upper`: from the second of its two singles (PS1).
  void SetFPRFIfNeeded(bool single, Arm64Gen::ARM64Reg reg, bool upper = false);
  void Force25BitPrecision(Arm64Gen::ARM64Reg output, Arm64Gen::ARM64Reg input);

  // <Fast path fault location, slow path handler location>
  std::map<const u8*, FastmemArea> m_fault_to_handler{};
  Arm64GPRCache gpr;
  Arm64FPRCache fpr;

  JitCommon::ConstantPropagation m_constant_propagation;

  JitArm64BlockCache blocks{*this};

  Arm64Gen::ARM64FloatEmitter m_float_emit;

  // Because B instructions can't jump farther than +/- 128 MiB, code memory is allocated like this:
  //
  // m_far_code_0: x MiB of unused space, followed by 64 - x MiB of far code
  // m_near_code_0: 64 MiB of near code
  // m_near_code_1: x MiB of asm routines, followed by 64 - x MiB of near code
  // m_far_code_1: 64 MiB of far code
  //
  // This ensures that:
  //
  // * Any code in m_near_code_0 can reach any code in m_far_code_0, and vice versa
  // * Any code in m_near_code_1 can reach any code in m_far_code_1, and vice versa
  // * Any near code can reach any near code
  // * Any code can reach any asm routine
  //
  // m_far_code_0 and m_far_code_1 can't reach each other, but that isn't needed, because all blocks
  // have their entry points in near code.

  Arm64Gen::ARM64CodeBlock m_near_code_0;
  Arm64Gen::ARM64CodeBlock m_near_code_1;
  Arm64Gen::ARM64CodeBlock m_far_code_0;
  Arm64Gen::ARM64CodeBlock m_far_code_1;

  Arm64Gen::ARM64CodeBlock m_far_code;
  bool m_in_far_code = false;

  // Backed up when we switch to far code.
  u8* m_near_code = nullptr;
  u8* m_near_code_end = nullptr;
  bool m_near_code_write_failed = false;

  Common::RangeSizeSet<u8*> m_free_ranges_near_0;
  Common::RangeSizeSet<u8*> m_free_ranges_near_1;
  Common::RangeSizeSet<u8*> m_free_ranges_far_0;
  Common::RangeSizeSet<u8*> m_free_ranges_far_1;

  std::unique_ptr<HostDisassembler> m_disassembler;
};
