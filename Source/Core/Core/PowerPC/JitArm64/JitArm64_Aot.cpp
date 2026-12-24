// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// JitArm64's AOT form: the modes are JitArm64_Aot.h's. This file is the image format's one home.
//
// An image is <prefix>.code and <prefix>.meta, linked into one dylib by retro-trainer's
// `cores/cores.sh aot link` (the code in __TEXT,__text between rt_aot_code and rt_aot_code_end,
// the meta in __TEXT,__const between rt_aot_meta and rt_aot_meta_end). The code is the shared
// routines (GenerateAsm's, AOT-shaped), from offset 0, then the blocks, then the links' stubs (none
// in an image made from the disc).
// The meta, little-endian, is ImageHeader, then u32 words: the routines' size, R_COUNT, the routine
// entry offsets (JitArm64::AotRoutines's order, then the quantized tables'), the link count, each
// link's ea and feature_flags (its slot is its index; "Links", below) and the offset of the links'
// stubs, then per block
//   ea, feature_flags, nops, nhooks, nfacts, code_off, code_len, ops[2 * nops] (each op's address
//   and word), hooks[2 * nhooks] (each op address HLE hooks, and its hook index), facts[4 * nfacts]
//   ("Facts", below),
// the ops in the order the analyzer left them. (An image made from the disc has slow paths among
// its blocks, and other records after the stubs' offset: JitArm64_AotDisc.cpp.) A block's key is
// its address, feature flags, ops and hooks: the hooks are the game's symbol state where it was
// compiled (HLE::GetHookByFunctionAddress), which changes as the game runs, and they change the
// code. A load refuses an image unless each checked header field is this core's (CheckHeader names
// the first that differs, with both values); a block is installed only where the analyzer, run on
// live memory, gives exactly its ops, and its facts hold.
//
// Growing an image (retro-trainer PLAN RT-129). An image is its own growable form: its meta holds
// every link in slot order and every block's whole record, so nothing is kept beside it. A shape
// run with DOLPHIN_AOT_FROM starts with that image's links in their slots (AotSeedLinks), so a
// block the image holds compiles there to the code the image holds, a link the image lacks takes
// the next slot after them, and the run's log says what it was seeded with ("S count hash", after
// its R line). An emit with DOLPHIN_AOT_FROM and DOLPHIN_AOT_LOG takes the image's records, then
// the log's: the log's S line must name that image's links, its L lines continue from them, and a
// block of the image the run compiled again must have compiled to the image's code. So a grown
// image's first links and blocks are the old image's, in its order, and only runs the image has
// not seen are replayed. Replayed alike, growing by a run gives the image one shape run of
// everything would: such a run meets the image's links first, then that run's, in the same order.

#include "Core/PowerPC/JitArm64/JitArm64_Aot.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <set>

#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <TargetConditionals.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#if TARGET_OS_OSX
#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#endif

#include "Common/CPUDetect.h"
#include "Common/FloatUtils.h"
#include "Core/Config/SessionSettings.h"
#include "Core/ConfigManager.h"
#include "Core/CoreTiming.h"
#include "Core/HLE/HLE.h"
#include "Core/HW/CPU.h"
#include "Core/HW/GPFifo.h"
#include "Core/HW/Memmap.h"
#include "Core/HW/ProcessorInterface.h"
#include "Core/PowerPC/CachedInterpreter/CachedInterpreter.h"
#include "Core/PowerPC/ConditionRegister.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/JitCommon/JitAsmCommon.h"
#include "Core/PowerPC/JitInterface.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PPCSymbolDB.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"

using namespace Arm64Gen;

namespace JitArm64Aot
{
static Settings s_settings;
static std::mutex s_report_mutex;
static bool s_report_pending = false;
static bool s_report_admitted = false;
static std::string s_report_detail;

bool ParseMode(const char* text, Mode* mode)
{
  static const std::pair<const char*, Mode> modes[] = {{"shape", Mode::Shape},
                                                       {"emit", Mode::Emit},
                                                       {"load", Mode::Load},
                                                       {"interp", Mode::Interp},
                                                       {"check", Mode::Check}};
  for (const auto& [name, m] : modes)
  {
    if (!strcmp(text, name))
    {
      *mode = m;
      return true;
    }
  }
  return false;
}

void Configure(const Settings& settings)
{
  s_settings = settings;
}

const Settings& GetSettings()
{
  return s_settings;
}

void Report(bool admitted, std::string detail)
{
  std::lock_guard lock(s_report_mutex);
  s_report_pending = true;
  s_report_admitted = admitted;
  s_report_detail = std::move(detail);
}

bool TakeReport(bool* admitted, std::string* detail)
{
  std::lock_guard lock(s_report_mutex);
  if (!s_report_pending)
    return false;
  s_report_pending = false;
  *admitted = s_report_admitted;
  *detail = s_report_detail;
  return true;
}

// The admitted image's state, from its admission (JitArm64::AotInit) to AotShutdown.
static std::atomic<const State*> s_live{nullptr};

bool LiveCounts(Counts* counts)
{
  const State* live = s_live.load();
  if (!live)
    return false;
  *counts = {live->stats.installs, live->stats.misses, live->stats.interp_blocks};
  return true;
}

u64 Fnv64(const void* data, size_t size, u64 h)
{
  const u8* p = static_cast<const u8*>(data);
  for (size_t i = 0; i < size; i++)
    h = (h ^ p[i]) * 0x100000001b3ULL;
  return h;
}

static u64 FnvString(const std::string& s, u64 h)
{
  return Fnv64(s.c_str(), s.size() + 1, h);
}

int Imports::Slot(const void* target) const
{
  const auto it = slot_of.find(target);
  return it == slot_of.end() ? -1 : it->second;
}

void Imports::Unresolved(const void* target, const char* what)
{
  unresolved_in_unit++;
  auto [it, fresh] = unresolved_seen.emplace(target, what);
  if (fresh)
  {
#ifndef _WIN32
    Dl_info info{};
    const char* sym = dladdr(target, &info) && info.dli_sname ? info.dli_sname : "?";
    const uintptr_t base = reinterpret_cast<uintptr_t>(info.dli_fbase);
    fprintf(stderr, "JitArm64 AOT: unresolved %s %p (%s, image offset %#" PRIxPTR ")\n", what,
            target, sym, base ? reinterpret_cast<uintptr_t>(target) - base : 0);
#else
    fprintf(stderr, "JitArm64 AOT: unresolved %s %p\n", what, target);
#endif
  }
}

int Imports::Add(const std::string& name, const void* value)
{
  const int slot = static_cast<int>(names.size());
  ASSERT_MSG(DYNA_REC, slot < static_cast<int>(PowerPC::PowerPCState::AOT_IMPORT_SLOTS),
             "AOT import table full");
  names.push_back(name);
  values.push_back(value);
  if (value)
    slot_of.emplace(value, slot);
  return slot;
}

void Imports::Set(int slot, const void* value)
{
  values[slot] = value;
  slot_of.emplace(value, slot);
}

void VMReport(const char* label)
{
#if defined(__APPLE__) && TARGET_OS_OSX
  mach_vm_address_t addr = 0;
  u32 exec = 0, wx = 0, anon_exec = 0;
  while (true)
  {
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    if (mach_vm_region(mach_task_self(), &addr, &size, VM_REGION_BASIC_INFO_64,
                       reinterpret_cast<vm_region_info_t>(&info), &count, &object) != KERN_SUCCESS)
      break;
    if (info.protection & VM_PROT_EXECUTE)
    {
      exec++;
      if (info.protection & VM_PROT_WRITE)
        wx++;
      char path[PROC_PIDPATHINFO_MAXSIZE];
      if (proc_regionfilename(getpid(), addr, path, sizeof(path)) <= 0)
        anon_exec++;
    }
    addr += size;
  }
  fprintf(stderr,
          "JitArm64 AOT VM %s: %u executable regions, %u writable and executable, %u executable "
          "with no file\n",
          label, exec, wx, anon_exec);
#else
  fprintf(stderr, "JitArm64 AOT VM %s: not counted on this platform\n", label);
#endif
}

// The header, as mupen64plus_next's v3 (retro-trainer's `cores/common.sh` aot_meta reads it):
// rom_md5 holds the game's identity (GameIdentity), count_per_op and count_per_op_denom_pot are 0
// (Dolphin's cycle counts are its op table's, in no header field), and the routines' size and
// entry points follow the header.
struct ImageHeader
{
  u32 magic, version, import_count, nblocks;
  u8 core_uuid[16], emit_uuid[16], rom_md5[16];
  u64 imports_hash, layout_hash, abi_hash;
  u32 count_per_op, count_per_op_denom_pot, code_size, reserved;
};
static_assert(sizeof(ImageHeader) == 104, "the header's size is part of IMAGE_VERSION");
constexpr u32 IMAGE_MAGIC = 0x31415452;

static bool IsZero16(const u8 b[16])
{
  return std::all_of(b, b + 16, [](u8 v) { return v == 0; });
}

// An image's <prefix>.meta as it is read back (an emit from an image, a shape run seeded from
// one): its header and the words after it. False for a file that is not there or is no whole
// number of words past a header.
struct MetaFile
{
  ImageHeader header;
  std::vector<u32> words;
};

static bool ReadMeta(const std::string& prefix, MetaFile* out)
{
  std::ifstream f(prefix + ".meta", std::ios::binary);
  if (!f)
    return false;
  const std::vector<u8> bytes{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
  if (bytes.size() < sizeof(ImageHeader) || (bytes.size() - sizeof(ImageHeader)) % 4 != 0)
    return false;
  memcpy(&out->header, bytes.data(), sizeof(ImageHeader));
  out->words.resize((bytes.size() - sizeof(ImageHeader)) / 4);
  memcpy(out->words.data(), bytes.data() + sizeof(ImageHeader), 4 * out->words.size());
  return true;
}

// The links of a meta's words, in slot order, into `keys`: the index of the word after them and
// their stubs' offset (where the blocks begin), or 0 for words that end inside them or name
// another routine table or more links than LINKS_MAX.
static size_t MetaLinks(const std::vector<u32>& words, std::vector<u64>* keys)
{
  size_t w = 2 + R_COUNT;
  if (words.size() < w + 1 || words[1] != R_COUNT)
    return 0;
  const u32 nlinks = words[w++];
  if (nlinks > LINKS_MAX || words.size() - w < 2ULL * nlinks + 1)
    return 0;
  for (u32 k = 0; k < nlinks; k++, w += 2)
    keys->push_back(AotKey(words[w], words[w + 1]));
  return w + 1;
}

// What a block log's S line says of the links its shape run was seeded with ("Growing an image"):
// one hash of their keys in slot order.
static u64 LinksHash(const std::vector<u64>& keys, size_t count)
{
  return Fnv64(keys.data(), 8 * count);
}

// This core build's LC_UUID (from the Mach-O image holding this function); false off Apple, and
// for an all-zero one, which names no build.
static bool SelfUuid(u8 out[16])
{
#ifdef __APPLE__
  Dl_info info{};
  if (!dladdr(reinterpret_cast<const void*>(&SelfUuid), &info) || !info.dli_fbase)
    return false;
  const auto* mh = static_cast<const mach_header_64*>(info.dli_fbase);
  const u8* p = reinterpret_cast<const u8*>(mh + 1);
  for (u32 i = 0; i < mh->ncmds; i++)
  {
    const auto* lc = reinterpret_cast<const load_command*>(p);
    if (lc->cmd == LC_UUID)
    {
      memcpy(out, reinterpret_cast<const uuid_command*>(lc)->uuid, 16);
      return !IsZero16(out);
    }
    p += lc->cmdsize;
  }
#endif
  return false;
}

static bool ParseHex16(const std::string& s, u8 out[16])
{
  int n = 0;
  for (char c : s)
  {
    if (c == '-')
      continue;
    const int v = c >= '0' && c <= '9' ? c - '0' :
                  c >= 'a' && c <= 'f' ? c - 'a' + 10 :
                  c >= 'A' && c <= 'F' ? c - 'A' + 10 :
                                         -1;
    if (v < 0 || n >= 32)
      return false;
    if (n & 1)
      out[n / 2] |= static_cast<u8>(v);
    else
      out[n / 2] = static_cast<u8>(v << 4);
    n++;
  }
  return n == 32 && !IsZero16(out);
}

static std::string Hex16(const u8 b[16])
{
  std::string s;
  char buf[3];
  for (int i = 0; i < 16; i++)
  {
    snprintf(buf, sizeof(buf), "%02X", b[i]);
    s += buf;
    if (i == 3 || i == 5 || i == 7 || i == 9)
      s += '-';
  }
  return s;
}

// The game an image belongs to: its ID and revision, hashed into 16 bytes (two FNV-64s).
static void GameIdentity(u8 out[16])
{
  const std::string id =
      SConfig::GetInstance().GetGameID() + "/" + std::to_string(SConfig::GetInstance().GetRevision());
  // the second hash from another basis, so the two halves differ
  const u64 a = FnvString(id, FNV64_BASIS), b = FnvString(id, ~FNV64_BASIS);
  memcpy(out, &a, 8);
  memcpy(out + 8, &b, 8);
}

#ifdef __GNUC__
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif

// Every PowerPCState member the code addresses off PPC_REG, by name, offset and size, the struct's
// size, and the JitBlockData members the dispatcher reads.
static u64 LayoutHash()
{
  u64 h = FNV64_BASIS;
  auto add = [&h](const char* name, size_t off, size_t size) {
    h = FnvString(name, h);
    const u64 v[2] = {off, size};
    h = Fnv64(v, sizeof(v), h);
  };
#define AOT_MEMBER(m) add(#m, offsetof(PowerPC::PowerPCState, m), sizeof(PowerPC::PowerPCState::m));
  // clang-format off
  AOT_MEMBER(pc) AOT_MEMBER(npc) AOT_MEMBER(stored_stack_pointer) AOT_MEMBER(gather_pipe_ptr)
  AOT_MEMBER(gather_pipe_base_ptr) AOT_MEMBER(gpr) AOT_MEMBER(ps) AOT_MEMBER(cr) AOT_MEMBER(msr)
  AOT_MEMBER(fpscr) AOT_MEMBER(feature_flags) AOT_MEMBER(Exceptions) AOT_MEMBER(downcount)
  AOT_MEMBER(xer_ca) AOT_MEMBER(xer_so_ov) AOT_MEMBER(xer_stringctrl) AOT_MEMBER(reserve_address)
  AOT_MEMBER(reserve) AOT_MEMBER(pagetable_update_pending) AOT_MEMBER(m_enable_dcache)
  AOT_MEMBER(sr) AOT_MEMBER(spr) AOT_MEMBER(mem_ptr) AOT_MEMBER(aot_gather_pipe_address)
  AOT_MEMBER(aot_fprf_result) AOT_MEMBER(aot_fprf_kind) AOT_MEMBER(aot_fprf_compare)
  // clang-format on
#undef AOT_MEMBER
      // the import slots and the modules' bases after them
      add("aot_imports", offsetof(PowerPC::PowerPCState, aot_imports),
          sizeof(PowerPC::PowerPCState::aot_imports) +
              sizeof(PowerPC::PowerPCState::aot_module_base));
  add("PowerPCState", 0, sizeof(PowerPC::PowerPCState));
  add("JitBlockData::feature_flags", offsetof(JitBlockData, feature_flags), 4);
  add("JitBlockData::effectiveAddress", offsetof(JitBlockData, effectiveAddress), 4);
  add("JitBlockData::normalEntry", offsetof(JitBlockData, normalEntry), 8);
  add("FAST_BLOCK_MAP_FALLBACK_ELEMENTS", JitBaseBlockCache::FAST_BLOCK_MAP_FALLBACK_ELEMENTS, 0);
  return h;
}
}  // namespace JitArm64Aot

using namespace JitArm64Aot;

// The registers and settings a block's code depends on, as they stand in this JIT: the jo flags,
// JitBase's JIT_SETTINGS that change what a block compiles to (the per-category bJIT*Off among
// them), whether the MMU's MMIO and gather pipe specializations are off (MMU::SetAotForm),
// and the link table's size.
u64 JitArm64::AotAbiHash() const
{
  std::string text = fmt::format(
      "PPC_REG={} MEM_REG={} DISPATCHER_PC={} bAFP={} fastmem={} memcheck={} fp_exceptions={} "
      "div_by_zero={} accurate_single={} gather_pipe={} blocklink={} blr={} branch_follow={} "
      "debug={} profile={} fprf={} accurate_nans={} accurate_fmadds={} dcbz_hack={} "
      "accurate_cache={} page_table_fastmem={} aot_form={} aot_links={}",
      static_cast<int>(PPC_REG), static_cast<int>(MEM_REG), static_cast<int>(DISPATCHER_PC),
      cpu_info.bAFP, jo.fastmem, jo.memcheck, jo.fp_exceptions, jo.div_by_zero_exceptions,
      jo.accurateSinglePrecision, jo.optimizeGatherPipe, jo.enableBlocklink,
      m_enable_blr_optimization, m_enable_branch_following, m_enable_debugging,
      m_enable_profiling, m_fprf, m_accurate_nans, m_accurate_fmadds, m_low_dcbz_hack,
      m_accurate_cpu_cache_enabled, m_page_table_fastmem_enabled, m_mmu.IsAotForm(), LINKS_MAX);
  const bool off[] = {bJITOff,
                      bJITLoadStoreOff,
                      bJITLoadStorelXzOff,
                      bJITLoadStorelwzOff,
                      bJITLoadStorelbzxOff,
                      bJITLoadStoreFloatingOff,
                      bJITLoadStorePairedOff,
                      bJITFloatingPointOff,
                      bJITIntegerOff,
                      bJITPairedOff,
                      bJITSystemRegistersOff,
                      bJITBranchOff,
                      bJITRegisterCacheOff};
  for (bool b : off)
    text += b ? '1' : '0';
  return Fnv64(text.data(), text.size());
}

const u8** JitArm64::QuantizedTable(int which)
{
  if (m_aot)
    return m_aot->quantized[which].data();
  const u8** table = reinterpret_cast<const u8**>(AlignCode16() + GetWritableRegionDiff());
  ReserveCodeSpace(8 * sizeof(u8*));
  return table;
}

// The routines an image carries, by name, in the order of its entry offsets and of their import
// slots (so their order is in AotImportsHash): the one list of them.
std::span<const JitArm64::AotRoutine> JitArm64::AotRoutines()
{
  static constexpr AotRoutine routines[] = {
      {"enter_code", &JitArm64::enter_code},
      {"dispatcher", &JitArm64::dispatcher},
      {"dispatcher_no_timing_check", &JitArm64::dispatcher_no_timing_check},
      {"dispatcher_no_check", &JitArm64::dispatcher_no_check},
      {"do_timing", &JitArm64::do_timing},
      {"dispatcher_exit", &JitArm64::dispatcher_exit},
      {"fres", &JitArm64::fres},
      {"frsqrte", &JitArm64::frsqrte},
      {"cdts", &JitArm64::cdts},
      {"cstd", &JitArm64::cstd},
      {"fprf_single", &JitArm64::fprf_single},
      {"fprf_double", &JitArm64::fprf_double},
      {"fmadds_eft", &JitArm64::fmadds_eft},
      {"ps_madd_eft", &JitArm64::ps_madd_eft},
  };
  static_assert(std::size(routines) == R_QUANTIZED);
  return routines;
}

// The quantized-routine tables, in the order of their routines' entry offsets (R_QUANTIZED + 8 * t).
std::span<const JitArm64::AotQuantizedTable> JitArm64::AotQuantizedTables()
{
  static constexpr AotQuantizedTable tables[] = {
      &JitArm64::paired_load_quantized, &JitArm64::single_load_quantized,
      &JitArm64::paired_store_quantized, &JitArm64::single_store_quantized};
  static_assert(R_QUANTIZED + 8 * std::size(tables) == R_COUNT);
  return tables;
}

// The import table, in an order every build of this source fixes: the routines (their values set
// once they exist), the quantized-routine tables, the objects and functions the code reaches, and
// every interpreter op FallBackToInterpreter may call, in opcode order.
void JitArm64::AotRegisterImports()
{
  Imports& im = m_aot->imports;
  for (const AotRoutine& r : AotRoutines())
    im.Add(fmt::format("routine:{}", r.name), nullptr);
  for (size_t t = 0; t < AotQuantizedTables().size(); t++)
    im.Add(fmt::format("quantized_table:{}", t), m_aot->quantized[t].data());

  auto& memory = m_system.GetMemory();
  auto obj = [&im](const char* name, const void* p) { im.Add(name, p); };
  auto fn = [&im](const char* name, auto f) { im.Add(name, reinterpret_cast<const void*>(f)); };
  obj("jit", this);
  obj("ppc_state", &m_ppc_state);
  obj("system", &m_system);
  obj("mmu", &m_mmu);
  obj("interpreter", &m_system.GetInterpreter());
  obj("power_pc", &m_system.GetPowerPC());
  obj("gpfifo", &m_system.GetGPFifo());
  obj("jit_interface", &m_system.GetJitInterface());
  obj("cpu_state", m_system.GetCPU().GetStatePtr());
  obj("interrupt_cause", &m_system.GetProcessorInterface().m_interrupt_cause);
  obj("logical_page_mappings", memory.GetLogicalPageMappingsBase());
  obj("physical_page_mappings", memory.GetPhysicalPageMappingsBase());
  obj("fast_block_map_fallback", blocks.GetFastBlockMapFallback());
  obj("block_bitset", blocks.GetBlockBitSet());
  for (u32 g = 0; g < LINKS_GROUPS; g++)
    im.Add(fmt::format("link_table:{}", g), m_aot->link_table.get() + g * LINKS_GROUP);
  obj("dbat_table", m_mmu.GetDBATTable().data());
  obj("ibat_table", m_mmu.GetIBATTable().data());
  obj("core_timing_globals", &m_system.GetCoreTiming().GetGlobals());
  obj("cr_table", PowerPC::ConditionRegister::s_crTable.data());
  obj("fres_expected", &Common::fres_expected);
  obj("frsqrte_expected", &Common::frsqrte_expected);
  obj("quantize_table", &m_quantizeTableS);
  obj("dequantize_table", &m_dequantizeTableS);
  fn("JitTrampoline", &JitTrampoline);
  fn("PowerPC::SettleFPRF", &PowerPC::SettleFPRF);
  fn("JitBase::Dispatch", &JitBase::Dispatch);
  fn("CoreTiming::GlobalAdvance", &CoreTiming::GlobalAdvance);
  fn("CoreTiming::GlobalIdle", &CoreTiming::GlobalIdle);
  fn("PowerPC::CheckExceptionsFromJIT", &PowerPC::CheckExceptionsFromJIT);
  fn("PowerPC::CheckExternalExceptionsFromJIT", &PowerPC::CheckExternalExceptionsFromJIT);
  fn("PowerPC::CheckAndHandleBreakPointsFromJIT", &PowerPC::CheckAndHandleBreakPointsFromJIT);
  fn("PowerPC::UpdatePerformanceMonitor", &PowerPC::UpdatePerformanceMonitor);
  fn("PowerPC::RoundingModeUpdated", &PowerPC::RoundingModeUpdated);
  fn("PowerPC::MMU::PageTableUpdatedFromJit", &PowerPC::MMU::PageTableUpdatedFromJit);
  fn("PowerPC::ReadFromJit<u8>", &PowerPC::ReadFromJit<u8>);
  fn("PowerPC::ReadFromJit<u16>", &PowerPC::ReadFromJit<u16>);
  fn("PowerPC::ReadFromJit<u32>", &PowerPC::ReadFromJit<u32>);
  fn("PowerPC::ReadFromJit<u64>", &PowerPC::ReadFromJit<u64>);
  fn("PowerPC::WriteFromJit<u8>", &PowerPC::WriteFromJit<u8>);
  fn("PowerPC::WriteFromJit<u16>", &PowerPC::WriteFromJit<u16>);
  fn("PowerPC::WriteFromJit<u32>", &PowerPC::WriteFromJit<u32>);
  fn("PowerPC::WriteFromJit<u64>", &PowerPC::WriteFromJit<u64>);
  fn("PowerPC::WriteU16SwapFromJit", &PowerPC::WriteU16SwapFromJit);
  fn("PowerPC::WriteU32SwapFromJit", &PowerPC::WriteU32SwapFromJit);
  fn("PowerPC::WriteU64SwapFromJit", &PowerPC::WriteU64SwapFromJit);
  fn("PowerPC::ClearDCacheLineFromJit", &PowerPC::ClearDCacheLineFromJit);
  fn("GPFifo::UpdateGatherPipe", &GPFifo::UpdateGatherPipe);
  fn("GPFifo::FastCheckGatherPipe", &GPFifo::FastCheckGatherPipe);
  fn("HLE::ExecuteFromJIT", &HLE::ExecuteFromJIT);
  fn("JitInterface::CompileExceptionCheckFromJIT", &JitInterface::CompileExceptionCheckFromJIT);
  fn("JitInterface::InvalidateICacheLineFromJIT", &JitInterface::InvalidateICacheLineFromJIT);
  fn("JitInterface::InvalidateICacheLinesFromJIT", &JitInterface::InvalidateICacheLinesFromJIT);

  // Every interpreter op, by the first opcode (primary, then the 10-bit extended field) that
  // selects it.
  for (u32 opcd = 0; opcd < 64; opcd++)
  {
    for (u32 sub = 0; sub < 1024; sub++)
    {
      UGeckoInstruction inst{(opcd << 26) | (sub << 1)};
      const void* f = reinterpret_cast<const void*>(Interpreter::GetInterpreterOp(inst));
      if (f && im.Slot(f) < 0)
        im.Add(fmt::format("interpreter:{}:{}", opcd, sub), f);
    }
  }

  im.base = PPC_REG;
  im.table_offset = PPCSTATE_OFF(aot_imports);
  static_assert(PPCSTATE_OFF(aot_imports) + 8 * PowerPC::PowerPCState::AOT_IMPORT_SLOTS <= 32760,
                "an import slot must be within an LDR's reach of PPC_REG");
}

void JitArm64::AotFillImportTable()
{
  const Imports& im = m_aot->imports;
  for (size_t i = 0; i < im.values.size(); i++)
    m_ppc_state.aot_imports[i] = im.values[i];
}

// The routine pointers and quantized tables GenerateAsm just set, into the routine slots.
void JitArm64::AotRegisterRoutines()
{
  auto& r = m_aot->routines;
  const auto routines = AotRoutines();
  for (size_t i = 0; i < routines.size(); i++)
    r[i] = this->*routines[i].member;
  for (size_t t = 0; t < AotQuantizedTables().size(); t++)
    for (int i = 0; i < 8; i++)
      r[R_QUANTIZED + 8 * t + i] = m_aot->quantized[t][i];
  for (u32 i = 0; i < R_QUANTIZED; i++)
    m_aot->imports.Set(i, r[i]);
  AotFillImportTable();
  // shape: the stubs at the end of the far code region, which the form does not use (cleared with
  // the cache, so written again)
  if (m_aot->mode == Mode::Shape)
  {
    u8* stubs = m_far_code_0.GetWritableCodeEnd() - LINK_STUB_SIZE * LINKS_MAX;
    m_aot->link_stubs = stubs;
    const u32 n = static_cast<u32>(m_aot->link_keys.size());
    const Common::ScopedJITPageWriteAndNoExecute write(stubs);
    for (u32 k = 0; k < n; k++)
    {
      AotEmitLinkStub(stubs + LINK_STUB_SIZE * k, k);
      m_aot->link_table[k] = stubs + LINK_STUB_SIZE * k;
    }
    FlushIcacheSection(stubs, stubs + LINK_STUB_SIZE * n);
  }
}

// Routine pointers from an image's entry offsets (load, interp).
void JitArm64::AotBindRoutines(const u8* code, const u32* entries)
{
  auto& r = m_aot->routines;
  for (u32 i = 0; i < R_COUNT; i++)
    r[i] = code + entries[i];
  const auto routines = AotRoutines();
  for (size_t i = 0; i < routines.size(); i++)
    this->*routines[i].member = r[i];
  const auto tables = AotQuantizedTables();
  for (size_t t = 0; t < tables.size(); t++)
  {
    for (int i = 0; i < 8; i++)
      m_aot->quantized[t][i] = r[R_QUANTIZED + 8 * t + i];
    this->*tables[t] = m_aot->quantized[t].data();
  }
  for (u32 i = 0; i < R_QUANTIZED; i++)
    m_aot->imports.Set(i, r[i]);
  AotFillImportTable();
  for (u32 k = 0; k < m_aot->link_keys.size(); k++)
    m_aot->link_table[k] = AotLinkStub(k);
}

// Links. Every exit to a known address (WriteExit) is linked as the JIT links, but through a table
// rather than by patching the exit's code, which an image cannot have written: slot k of the table
// is the exit's (address, feature flags) for every exit that names them, assigned the first time
// a shape run compiles one and logged ("L k ea feature_flags"), so the emit, which compiles from
// the log, gives each the same slot, and the image lists them in slot order. A block compiled
// (shape) or installed (load, interp) takes its key's slot, and a destroyed one gives it back to
// the link's stub unless a block of the same key took it since; a slot assigned after its block
// was compiled holds the stub until that block is compiled again. The stub sets DISPATCHER_PC to
// the address and enters dispatcher_no_timing_check, whose lookup finds, installs or interprets
// the block. The exit checks the time first, as a linked exit does, and sets DISPATCHER_PC only
// on its way to do_timing: the dispatcher's code is never between two linked blocks. (An image made
// from the disc has no stubs, and links its exits otherwise: JitArm64_AotForm.cpp, "The exits".)
bool JitArm64::AotAddLink(u64 key)
{
  const u32 k = static_cast<u32>(m_aot->link_keys.size());
  if (k == LINKS_MAX || !m_aot->link_slot_of.emplace(key, k).second)
    return false;
  m_aot->link_keys.push_back(key);
  return true;
}

// What slot k holds while its block is not there
const u8* JitArm64::AotLinkStub(u32 k) const
{
  return m_aot->from_disc ? nullptr : m_aot->link_stubs + LINK_STUB_SIZE * k;
}

void JitArm64::AotEmitLinkStub(u8* at, u32 k)
{
  const u32 destination = static_cast<u32>(m_aot->link_keys[k]);
  ARM64XEmitter e(at, at + LINK_STUB_SIZE);
  e.SetAotResolver(&m_aot->imports);
  e.MOVZ(DISPATCHER_PC, destination & 0xffff);
  e.MOVK(DISPATCHER_PC, destination >> 16, ShiftAmount::Shift16);
  e.AotLoadImport(ARM64Reg::X30, dispatcher_no_timing_check, "link stub");
  e.BR(ARM64Reg::X30);
  ASSERT(e.GetCodePtr() == at + LINK_STUB_SIZE && !e.HasWriteFailed());
}

u32 JitArm64::AotLinkSlot(u32 destination)
{
  const u64 key = AotLinkKey(destination);
  if (const auto it = m_aot->link_slot_of.find(key); it != m_aot->link_slot_of.end())
    return it->second;
  // The table is full (the shape run's exits from here on went to the dispatcher, and its log
  // names no more links), or, in emit, a link the log does not name (the emit refuses the image)
  if (m_aot->link_keys.size() == LINKS_MAX)
  {
    m_aot->links_short = true;
    return UINT32_MAX;
  }
  if (m_aot->from_disc)
  {
    AotAddLink(key);
    return static_cast<u32>(m_aot->link_keys.size() - 1);
  }
  if (m_aot->mode != Mode::Shape)
  {
    m_aot->stats.link_misses++;
    return UINT32_MAX;
  }
  AotAddLink(key);
  const u32 k = static_cast<u32>(m_aot->link_keys.size() - 1);
  u8* stub = const_cast<u8*>(AotLinkStub(k));
  {
    const Common::ScopedJITPageWriteAndNoExecute write(stub);
    AotEmitLinkStub(stub, k);
    FlushIcacheSection(stub, stub + LINK_STUB_SIZE);
  }
  m_aot->link_table[k] = stub;
  if (m_aot->log)
    fprintf(m_aot->log, "L %u %08x %x\n", k, destination, m_ppc_state.feature_flags);
  return k;
}

// X30 = what slot k holds
void JitArm64::AotLoadLinkSlot(u32 k)
{
  AotLoadImport(ARM64Reg::X30, m_aot->link_table.get() + k / LINKS_GROUP * LINKS_GROUP,
                "link_table");
  LDR(IndexType::Unsigned, ARM64Reg::X30, ARM64Reg::X30, k % LINKS_GROUP * 8);
}

void JitArm64::AotLink(const JitBlock& block)
{
  const u64 key = AotBlockKey(block);
  if (const auto it = m_aot->link_slot_of.find(key); it != m_aot->link_slot_of.end())
    m_aot->link_table[it->second] = block.normalEntry;
}

void JitArm64::AotUnlink(const JitBlock& block)
{
  if (!m_aot || !m_aot->link_table)
    return;
  const u64 key = AotBlockKey(block);
  if (const auto it = m_aot->link_slot_of.find(key);
      it != m_aot->link_slot_of.end() && m_aot->link_table[it->second] == block.normalEntry)
  {
    m_aot->link_table[it->second] = AotLinkStub(it->second);
    m_aot->stats.unlinks++;
  }
}

// Waits (retro-trainer PLAN RT-135). A guest thread that polls RAM until another sets it turns a
// loop, and until the next event nothing can end it. PPCAnalyzer's idle loops are such loops of one
// block; this is for those of two. At the exit from this block back to the other,
// with time left, the code reads what the loop polls again and, where it would go round once more,
// takes at once every whole turn whose own timing checks would all pass. What is left of the
// downcount is what those turns would have left, so the next event, interrupt and thread switch
// land on the instruction they would have: the skip changes no result, and a run that turns the
// loop instead (the Cached Interpreter's, for a missed block) ends in the same state.
//
// The loop is the path from `destination` round to this exit, through this block's start: straight
// code up to a branch to this block's start, then the ops this block has just run. It may hold
// lbz, lhz, lha and lwz from a register it does not write, cmpwi and cmplwi, bc, nop and, in this
// block, b. Each block compares only what it loaded itself, and branches only on what it compared
// itself. So a turn takes nothing from the turn before; what this block leaves of it is as it has
// just left it; and the other block writes its own part again before the next timing check. With
// anything else in the loop (a store, a count, a call) it is turned. Whether a load is plain RAM is
// asked at the skip, as the load itself asks it (EmitBackpatchRoutine's page lookup).
//
// The path is read from this block's own words, so whether a block has a skip is a function of its
// record, and it goes when any of those words is invalidated. A block that does not hold the other
// block's words has none.
//
// Called with the guest registers flushed, the downcount (positive) in W0 and the guest code left:
// any register but the JIT's own is free, and the flags. W0 is the downcount still (or CYCLES, in an
// image from the disc). False where there is no skip.
bool JitArm64::AotSkipWait(u32 destination)
{
  if (js.op->branchTo != destination || jo.memcheck || m_accurate_cpu_cache_enabled ||
      m_enable_debugging || (m_ppc_state.feature_flags & FEATURE_FLAG_PERFMON) != 0)
  {
    return false;
  }

  struct Compare
  {
    int value = -1;
    bool is_signed = false;
    u32 immediate = 0;
  };
  struct Step
  {
    UGeckoInstruction inst;  // a load, or a bc
    int value = -1;          // a load's: the value it gives
    Compare compare{};       // a bc's: what it tests
    bool taken = false;
  };
  constexpr u32 MAX_OPS = 16;
  constexpr int MAX_VALUES = 6;  // W2 to W7
  const auto value_reg = [](int value) { return ARM64Reg::W2 + value; };

  std::vector<Step> steps;
  // The value each register, and the compare each CR field, holds of those the block being walked
  // has made
  std::array<int, 32> gpr_value;
  gpr_value.fill(-1);
  std::array<Compare, 8> compares{};
  BitSet32 bases, written;
  u32 cycles = 0;
  int values = 0;
  bool in_this_block = false;
  u32 pc = destination;
  for (u32 n = 0;; n++)
  {
    const auto end = m_code_buffer.begin() + code_block.m_num_instructions;
    const auto op = std::find_if(m_code_buffer.begin(), end,
                                 [pc](const PPCAnalyst::CodeOp& o) { return o.address == pc; });
    if (n == MAX_OPS || op == end || HLE::GetHookByFunctionAddress(m_ppc_symbol_db, pc))
      return false;
    if (pc == js.blockStart)
    {
      in_this_block = true;
      gpr_value.fill(-1);
      compares = {};
    }
    const UGeckoInstruction inst = op->inst;
    // By its place, not its address: a block that branches back into itself holds an op twice, and
    // has not come to the second as the walk does
    const bool last = in_this_block && &*op == js.op;
    cycles += op->opinfo->num_cycles;
    pc += 4;
    switch (inst.OPCD)
    {
    case 32:  // lwz
    case 34:  // lbz
    case 40:  // lhz
    case 42:  // lha
      // (nor one at an offset that moves with a module: its immediate is no constant)
      if (inst.RA == 0 || values == MAX_VALUES || AotHasRelocatedHalf(op->address))
        return false;
      bases[inst.RA] = true;
      written[inst.RD] = true;
      gpr_value[inst.RD] = values;
      steps.push_back({.inst = inst, .value = values++});
      break;
    case 10:  // cmpli
    case 11:  // cmpi
      if (inst.L || gpr_value[inst.RA] < 0)
        return false;
      compares[inst.CRFD] = {gpr_value[inst.RA], inst.OPCD == 11,
                             inst.OPCD == 11 ? static_cast<u32>(s32{inst.SIMM_16}) : inst.UIMM};
      break;
    case 16:  // bc
    {
      const Compare& compare = compares[inst.BI >> 2];
      if ((inst.BO & BO_DONT_DECREMENT_FLAG) == 0 || (inst.BO & BO_DONT_CHECK_CONDITION) != 0 ||
          inst.LK || (inst.BI & 3) == 3 || compare.value < 0)
      {
        return false;
      }
      const bool taken = last || (!in_this_block && op->branchTo == js.blockStart);
      steps.push_back({.inst = inst, .compare = compare, .taken = taken});
      if (taken)
        pc = op->branchTo;
      break;
    }
    case 18:  // b
      if (inst.LK || !in_this_block)
        return false;
      pc = op->branchTo;
      break;
    default:
      if (inst.hex != 0x60000000)  // nop
        return false;
    }
    if (last)
      break;
  }
  if (values == 0 || (bases & written))
    return false;

  // One more turn on memory as it is, into W2 and up; W0 stays the downcount
  std::vector<FixupBranch> turn;
  for (const Step& step : steps)
  {
    if (step.value >= 0)
    {
      const ARM64Reg value = value_reg(step.value);
      LDR(IndexType::Unsigned, ARM64Reg::W1, PPC_REG, PPCSTATE_OFF_GPR(step.inst.RA));
      ADDI2R(ARM64Reg::W1, ARM64Reg::W1, static_cast<u32>(s32{step.inst.SIMM_16}), ARM64Reg::W8);
      LSR(ARM64Reg::W30, ARM64Reg::W1, PowerPC::BAT_INDEX_SHIFT);
      LDR(ARM64Reg::X30, MEM_REG, ArithOption(ARM64Reg::W30, true));
      turn.push_back(CBZ(ARM64Reg::X30));
      AND(ARM64Reg::W1, ARM64Reg::W1, LogicalImm(PowerPC::BAT_PAGE_SIZE - 1, GPRSize::B32));
      switch (step.inst.OPCD)
      {
      case 32:
        LDR(value, ARM64Reg::X30, ARM64Reg::X1);
        REV32(value, value);
        break;
      case 34:
        LDRB(value, ARM64Reg::X30, ARM64Reg::X1);
        break;
      default:
        LDRH(value, ARM64Reg::X30, ARM64Reg::X1);
        REV16(value, value);
        if (step.inst.OPCD == 42)
          SXTH(value, value);
      }
    }
    else
    {
      const auto& [value, is_signed, immediate] = step.compare;
      CMPI2R(value_reg(value), immediate, ARM64Reg::W8);
      const CCFlags met[] = {is_signed ? CC_LT : CC_LO, is_signed ? CC_GT : CC_HI, CC_EQ};
      const CCFlags cc = met[step.inst.BI & 3];
      // Out where the turn would leave the loop (a condition and its inverse differ in the low bit)
      const bool stays_if_met = ((step.inst.BO & BO_BRANCH_IF_TRUE) != 0) == step.taken;
      turn.push_back(B(stays_if_met ? static_cast<CCFlags>(cc ^ 1) : cc));
    }
  }
  // The turns after which the downcount is still positive: d -> (d - 1) % cycles + 1. It only
  // falls, so every check inside those turns passed too.
  const ARM64Reg count = AotDiscForm() ? CYCLES : ARM64Reg::W0;
  SUB(count, count, 1);
  MOVI2R(ARM64Reg::W1, cycles);
  UDIV(ARM64Reg::W8, count, ARM64Reg::W1);
  MSUB(count, ARM64Reg::W8, ARM64Reg::W1, count);
  ADD(count, count, 1);
  StoreDowncount(count);
  for (const FixupBranch& t : turn)
    SetJumpTarget(t);
  m_aot->stats.waits++;
  if (m_aot->mode == Mode::Emit)
  {
    fprintf(stderr, "JitArm64 AOT emit: %08x: the wait left at %08x (%08x) for %08x is skipped\n",
            js.blockStart, js.op->address, js.op->inst.hex, destination);
  }
  return true;
}

// Facts. What a block compiles to depends, besides its words and hooks, on a few answers about the
// machine's state when it is compiled: whether a constant address is plain RAM under the BATs (a
// BAT change clears the JIT's blocks), and whether the block may assume its one GQR is 0 (the JIT's
// pairedQuantizeAddresses and the GQR; its code checks the GQR at its start). The JIT asks each
// through AotFact. A shape run logs the answers with the block, in the order they were asked; the
// emit answers each from the log, so it compiles the same code; and a load installs a block only
// where AotFactLive gives every yes again on the live state; a no only left code out.
bool JitArm64::AotFactLive(Fact kind, u32 a, u32 b, u32 ea) const
{
  switch (kind)
  {
  case Fact::Ram:
    return m_mmu.IsOptimizableRAMAddress(a, b);
  case Fact::PairedQuantize:
    return AssumesNoPairedQuantize(ea);
  }
  return false;
}

bool JitArm64::AotFact(Fact kind, u32 a, u32 b)
{
  if (!m_aot)
    return AotFactLive(kind, a, b, js.blockStart);
  bool answer;
  if (m_aot->from_disc)
  {
    // What an image from the disc assumes, checked where a block is installed like any fact: the
    // cached mirror of the two RAMs is plain RAM (nothing is with translation off:
    // MMU::IsOptimizableRAMAddress), and GQR0 holds 0 (the SDK's float quantizer), no
    // other
    answer = kind == Fact::Ram ? (m_ppc_state.feature_flags & FEATURE_FLAG_MSR_DR) != 0 &&
                                     ((a >= 0x80000000 && a + (b >> 3) <= 0x81800000) ||
                                      (a >= 0x90000000 && a + (b >> 3) <= 0x94000000)) :
                                 code_block.m_gqr_used.Count() == 1 && code_block.m_gqr_used[0] &&
                                     !code_block.m_gqr_modified[0];
  }
  else if (m_aot->mode == Mode::Emit && m_aot->emit_facts)
  {
    const std::vector<u32>& logged = *m_aot->emit_facts;
    size_t& i = m_aot->emit_fact;
    if (i + 4 > logged.size() || logged[i] != static_cast<u32>(kind) || logged[i + 1] != a ||
        logged[i + 2] != b)
    {
      m_aot->emit_facts_differ = true;
      return AotFactLive(kind, a, b, js.blockStart);
    }
    answer = logged[i + 3] != 0;
    i += 4;
  }
  else
  {
    answer = AotFactLive(kind, a, b, js.blockStart);
  }
  m_aot->facts.insert(m_aot->facts.end(), {static_cast<u32>(kind), a, b, static_cast<u32>(answer)});
  return answer;
}

bool JitArm64::AotFactsHold(std::span<const u32> facts, u32 ea) const
{
  for (size_t i = 0; i + 4 <= facts.size(); i += 4)
  {
    // A fact answered no asks for nothing: the code compiled without it is right either way
    const u32* f = &facts[i];
    if (f[3] != 0 && !AotFactLive(static_cast<Fact>(f[0]), f[1], f[2], ea))
      return false;
  }
  return true;
}

// Whether an image with header `got` is of this build's form and this game: its records can be
// this build's (an emit from it, a shape run seeded from it). The loading build and the code's
// size are not asked; AotOpenImage asks them of an image it runs.
bool JitArm64::AotSameForm(const u8* got_bytes) const
{
  ImageHeader got, want;
  memcpy(&got, got_bytes, sizeof(got));
  u8 want_bytes[sizeof(ImageHeader)];
  AotHeader(want_bytes, IMAGE_VERSION, got.nblocks, got.code_size, nullptr);
  memcpy(&want, want_bytes, sizeof(want));
  return got.magic == want.magic && got.version == want.version &&
         got.import_count == want.import_count && got.imports_hash == want.imports_hash &&
         got.layout_hash == want.layout_hash && got.abi_hash == want.abi_hash &&
         !memcmp(got.rom_md5, want.rom_md5, 16);
}

// shape, seeded ("Growing an image"): the links of the image <from>.meta into their slots, before
// the routines and the links' stubs are generated. False, saying why, for an image that cannot
// seed this run.
bool JitArm64::AotSeedLinks(const std::string& from, std::string* why)
{
  MetaFile meta;
  if (!ReadMeta(from, &meta))
  {
    *why = fmt::format("cannot read the image {}.meta", from);
    return false;
  }
  if (!AotSameForm(reinterpret_cast<const u8*>(&meta.header)))
  {
    *why = fmt::format("the image {} is not of this form and game", from);
    return false;
  }
  std::vector<u64> keys;
  if (!MetaLinks(meta.words, &keys))
  {
    *why = fmt::format("the image {}.meta ends inside its link table", from);
    return false;
  }
  for (const u64 key : keys)
  {
    if (!AotAddLink(key))
    {
      *why = fmt::format("the image {} lists the link {:08x} twice", from, static_cast<u32>(key));
      return false;
    }
  }
  m_aot->seed_links = keys.size();
  return true;
}

void JitArm64::AotInit()
{
  const Settings& cfg = GetSettings();
  m_aot = std::make_unique<State>();
  m_aot->mode = cfg.mode == Mode::Check ? Mode::Interp : cfg.mode;  // a check runs an interp
  m_aot->from_disc = cfg.mode == Mode::Emit && cfg.log.empty() && cfg.from.empty();

  // No fastmem arena (InitFastmemArena is not called), so no fastmem (JitBase::RefreshConfig)
  jo.fastmem_arena = false;
  RefreshConfig();

  // shape: the JIT's MAP_JIT cache; emit: plain memory, never executed
  if (cfg.mode == Mode::Shape || cfg.mode == Mode::Emit)
    AllocCodeRegions(cfg.mode == Mode::Shape);

  // Off, as MMU::SetAotForm says: a gather pipe store takes the MMIO path, as the Cached
  // Interpreter's does (but in an image from the disc: JitArm64_AotForm.cpp, "The gather pipe")
  jo.optimizeGatherPipe = false;
  SetBlockLinkingEnabled(false);
  SetOptimizationEnabled(true);
  gpr.Init(this);
  fpr.Init(this);
  blocks.Init();
  code_block.m_stats = &js.st;
  code_block.m_gpa = &js.gpa;
  code_block.m_fpa = &js.fpa;
  InitBLROptimization();

  if (!cfg.log_blocks.empty() && cfg.mode == Mode::Interp)
  {
    m_aot->block_log.open(cfg.log_blocks);
    if (!m_aot->block_log)
    {
      fprintf(stderr, "JitArm64 AOT: cannot write %s\n", cfg.log_blocks.c_str());
      std::exit(2);
    }
  }

  m_aot->link_table = std::make_unique<const u8*[]>(LINKS_MAX);
  AotRegisterImports();
  SetAotResolver(&m_aot->imports);

  if (cfg.mode == Mode::Shape || cfg.mode == Mode::Emit)
  {
    const bool seeded = cfg.mode == Mode::Shape && !cfg.from.empty();
    if (std::string why; seeded && !AotSeedLinks(cfg.from, &why))
    {
      fprintf(stderr, "JitArm64 AOT: no shape run seeded from an image: %s\n", why.c_str());
      std::exit(2);
    }
    GenerateAsmAndResetFreeMemoryRanges();
    if (cfg.mode == Mode::Shape)
    {
      m_aot->log = fopen(cfg.log.c_str(), "w");
      if (!m_aot->log)
      {
        fprintf(stderr, "JitArm64 AOT: cannot write the block log %s\n", cfg.log.c_str());
        std::exit(2);
      }
      fprintf(m_aot->log, "R %zu %016" PRIx64 " %zu %016" PRIx64 " %016" PRIx64 "\n",
              m_aot->routines_size, Fnv64(m_aot->routines_begin, m_aot->routines_size),
              m_aot->imports.names.size(), AotImportsHash(), AotAbiHash());
      if (seeded)
      {
        fprintf(m_aot->log, "S %zu %016" PRIx64 "\n", m_aot->seed_links,
                LinksHash(m_aot->link_keys, m_aot->seed_links));
        fprintf(stderr, "JitArm64 AOT: seeded with the %zu links of %s\n", m_aot->seed_links,
                cfg.from.c_str());
      }
      fflush(m_aot->log);
      VMReport("at init");
    }
    return;
  }

  // load, interp
  std::string why;
  if (!AotOpenImage(cfg.image, &why))
  {
    const std::string refused = "refused " + cfg.image + ": " + why;
    fprintf(stderr, "JitArm64 AOT: %s\n", refused.c_str());
    Report(false, refused);
    if (cfg.mode == Mode::Load)
    {
      fflush(stderr);
      std::_Exit(4);
    }
    AotStartInterpreter();
    m_aot_refused = true;
    return;
  }
  const std::string admitted = fmt::format("admitted {}, {} blocks", cfg.image,
                                           m_aot->image_blocks.size() + m_aot->disc_blocks.size());
  fprintf(stderr, "JitArm64 AOT: %s\n", admitted.c_str());
  Report(true, admitted);
  JitArm64Aot::s_live.store(m_aot.get());
  if (cfg.mode == Mode::Interp || cfg.mode == Mode::Check)
    AotStartInterpreter();
  VMReport("at image load");
}

u64 JitArm64::AotImportsHash() const
{
  u64 h = FNV64_BASIS;
  for (const std::string& name : m_aot->imports.names)
    h = FnvString(name, h);
  return h;
}

void JitArm64::AotStartInterpreter()
{
  m_aot_ci = std::make_unique<CachedInterpreter>(m_system);
  m_aot_ci->SetJitTiming(this);
  m_aot_ci->Init();
  blocks.SetShadowCache(m_aot_ci->GetBlockCache());
}

// The routines GenerateAsm just made: where they start and how long they are.
void JitArm64::AotRoutinesGenerated(const u8* begin, const u8* end)
{
  m_aot->routines_begin = begin;
  m_aot->routines_size = static_cast<size_t>(end - begin);
  AotRegisterRoutines();
}

// `core_uuid`: the loading build's LC_UUID, or null for this build's own. False when this build
// has no LC_UUID (off Apple): no image may name it.
bool JitArm64::AotHeader(u8* out, u32 version, u32 nblocks, u32 code_size,
                         const u8* core_uuid) const
{
  ImageHeader h{};
  h.magic = IMAGE_MAGIC;
  h.version = version;
  h.import_count = static_cast<u32>(m_aot->imports.names.size());
  h.nblocks = nblocks;
  const bool ok = SelfUuid(h.emit_uuid);
  memcpy(h.core_uuid, core_uuid ? core_uuid : h.emit_uuid, 16);
  GameIdentity(h.rom_md5);
  h.imports_hash = AotImportsHash();
  h.layout_hash = LayoutHash();
  h.abi_hash = AotAbiHash();
  if (version == DISC_IMAGE_VERSION)  // read by the compile too; an image from runs never said so
    h.abi_hash = FnvString(Config::Get(Config::SESSION_USE_FMA) ? "fma" : "no fma", h.abi_hash);
  h.code_size = code_size;
  memcpy(out, &h, sizeof(h));
  return ok;
}

bool JitArm64::AotOpenImage(const std::string& path, std::string* why)
{
#ifdef _WIN32
  *why = "images are dylibs, which this platform does not open";
  return false;
#else
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle)
  {
    *why = fmt::format("dlopen: {}", dlerror());
    return false;
  }
  const auto* code = static_cast<const u8*>(dlsym(handle, "rt_aot_code"));
  const auto* code_end = static_cast<const u8*>(dlsym(handle, "rt_aot_code_end"));
  const auto* meta = static_cast<const u8*>(dlsym(handle, "rt_aot_meta"));
  const auto* meta_end = static_cast<const u8*>(dlsym(handle, "rt_aot_meta_end"));
  auto refuse = [&](std::string text) {
    *why = std::move(text);
    dlclose(handle);
    return false;
  };
  if (!code || !code_end || !meta || !meta_end ||
      meta_end - meta < static_cast<ptrdiff_t>(sizeof(ImageHeader)))
  {
    return refuse("symbols: no rt_aot_code..rt_aot_code_end and rt_aot_meta..rt_aot_meta_end");
  }

  ImageHeader got, want;
  memcpy(&got, meta, sizeof(got));
  u8 want_bytes[sizeof(ImageHeader)];
  const bool from_disc = got.version != IMAGE_VERSION;  // or of neither, and refused as that
  if (!AotHeader(want_bytes, from_disc ? DISC_IMAGE_VERSION : IMAGE_VERSION, got.nblocks,
                 static_cast<u32>(code_end - code), nullptr))
    return refuse("core_uuid: this core build has no LC_UUID to check the image's against");
  memcpy(&want, want_bytes, sizeof(want));
#define AOT_FIELD(f)                                                                               \
  if (got.f != want.f)                                                                             \
    return refuse(fmt::format(#f ": the image has {:#x}, this core {:#x}", static_cast<u64>(got.f), \
                              static_cast<u64>(want.f)));
#define AOT_BYTES(f)                                                                               \
  if (memcmp(got.f, want.f, 16))                                                                   \
    return refuse(fmt::format(#f ": the image has {}, this core {}", Hex16(got.f), Hex16(want.f)));
  AOT_FIELD(magic)
  AOT_FIELD(version)
  AOT_BYTES(core_uuid)
  AOT_FIELD(import_count)
  AOT_FIELD(imports_hash)
  AOT_FIELD(layout_hash)
  AOT_FIELD(abi_hash)
  AOT_BYTES(rom_md5)
  AOT_FIELD(count_per_op)
  AOT_FIELD(count_per_op_denom_pot)
  AOT_FIELD(code_size)
#undef AOT_FIELD
#undef AOT_BYTES

  const u32* w = reinterpret_cast<const u32*>(meta + sizeof(ImageHeader));
  const u32* end = reinterpret_cast<const u32*>(meta_end);
  if (end - w < 2 + static_cast<ptrdiff_t>(R_COUNT) || w[1] != R_COUNT || w[0] > got.code_size)
    return refuse("routines: not this core's routine table");
  const u32 routines_size = w[0];
  const u32* entries = w + 2;
  for (u32 i = 0; i < R_COUNT; i++)
    if (entries[i] >= routines_size)
      return refuse(fmt::format("routines: entry {} at {:#x} is past their end", i, entries[i]));
  w = entries + R_COUNT;
  if (end - w < 1 || static_cast<u64>(end - w - 1) < 2ULL * w[0] || w[0] > LINKS_MAX)
    return refuse("links: the meta ends inside the link table, or it is past LINKS_MAX");
  const u32 nlinks = *w++;
  m_aot->link_keys.clear();
  m_aot->link_slot_of.clear();
  for (u32 k = 0; k < nlinks; k++, w += 2)
  {
    if (!AotAddLink(AotKey(w[0], w[1])))
      return refuse(fmt::format("links: link {} ({:08x}) is listed twice", k, w[0]));
  }
  if (end - w < 1)
    return refuse("links: the meta ends before their stubs' offset");
  const u32 stubs_off = *w++;
  m_aot->image_blocks.clear();
  m_aot->from_disc = from_disc;
  if (std::string bad; from_disc && !AotReadDiscRecords(w, end, got.nblocks, &bad))
    return refuse("records: " + bad);
  for (u32 i = 0; i < got.nblocks && !from_disc; i++)
  {
    if (end - w < 7)
      return refuse(fmt::format("blocks: the meta ends inside block {}", i));
    ImageBlock b{w[0], w[1], w[2], w[3], w[4], w[5], w[6], w + 7, nullptr, nullptr};
    if (static_cast<u64>(end - b.ops) < 2ULL * b.nops + 2ULL * b.nhooks + 4ULL * b.nfacts ||
        static_cast<u64>(b.code_off) + b.code_len > got.code_size || b.code_off < routines_size)
      return refuse(fmt::format("blocks: block {} ({:08x}) is out of bounds", i, b.ea));
    b.hooks = b.ops + 2 * b.nops;
    b.facts = b.hooks + 2 * b.nhooks;
    m_aot->image_blocks.emplace(AotKey(b.ea, b.feature_flags), b);
    w = b.facts + 4 * b.nfacts;
  }
  if (!from_disc && (stubs_off < routines_size ||
                     static_cast<u64>(stubs_off) + u64{LINK_STUB_SIZE} * nlinks > got.code_size))
    return refuse("links: their stubs are not inside the code");
  m_aot->link_stubs = code + stubs_off;
  m_aot->image_handle = handle;
  m_aot->image_code = code;
  m_aot->image_code_size = static_cast<size_t>(code_end - code);
  blocks.SetImageCode(code, code_end);
  AotBindRoutines(code, entries);
  return true;
#endif
}

// A block the dispatcher did not find: install the image's block for it when its ops are the
// analyzer's on live memory; otherwise load stops, and interp runs it on the Cached Interpreter.
void JitArm64::AotMiss(u32 em_address)
{
  PowerPC::SettleFPRF(m_ppc_state);  // for the Cached Interpreter
  // A block the Cached Interpreter holds already missed the image when it was first reached
  if (m_aot_ci && m_aot_ci->AotHasBlock())
  {
    m_aot->stats.interp_blocks++;
    m_aot_ci->AotExecuteOneBlock();
    return;
  }
  const u32 nextPC = analyzer.Analyze(em_address, &code_block, &m_code_buffer, m_code_buffer.size());
  if (code_block.m_memory_exception)
  {
    m_ppc_state.npc = nextPC;
    m_ppc_state.Exceptions |= EXCEPTION_ISI;
    m_system.GetPowerPC().CheckExceptions();
    m_system.GetJitInterface().UpdateMembase();
    return;
  }
  const u32 ff = m_ppc_state.feature_flags;
  if (AotTryInstall(em_address, AotKey(em_address, ff), -1, 0) || AotFindModule(em_address))
    return;
  m_aot->stats.misses++;
  // Named, so a miss is a report of the address: a root the image's maker did not have
  if (m_aot->stats.misses <= 64 && m_aot->mode != Mode::Load)
    fprintf(stderr, "JitArm64 AOT: missed %08x (feature flags %x)\n", em_address, ff);
  if (m_aot->mode == Mode::Load)
  {
    fprintf(stderr, "JitArm64 AOT: miss at %08x (feature flags %x)\n", em_address,
            m_ppc_state.feature_flags);
    AotReport();
    fflush(stderr);
    std::_Exit(5);  // from the CPU thread: no static destructors under the other threads
  }
  m_aot->stats.interp_blocks++;
  m_aot_ci->AotExecuteOneBlock();
}

// Installs the block of `key` whose words, hooks and facts are those of the block just analyzed at
// `em_address`; false when the image has none. With a module, its words are those it has at `base`.
bool JitArm64::AotTryInstall(u32 em_address, u64 key, s32 module, u32 base)
{
  if (!m_aot->disc_blocks.empty())
  {
    const auto it = std::ranges::lower_bound(m_aot->disc_blocks, key, {}, &DiscBlock::Key);
    if (it == m_aot->disc_blocks.end() || it->Key() != key || !AotBlockHooks().empty())
      return false;
    // The analyzer forms a block from its words and where they end, so where each word it read here
    // is the disc's, it is the block the emit compiled
    for (u32 i = 0; i < code_block.m_num_instructions; i++)
      if (AotFileWord(m_code_buffer[i].address, module, base) != m_code_buffer[i].inst.hex)
        return false;
    if (it->facts >= m_aot->disc_facts.size())
      return false;
    const std::span<const u32> facts = m_aot->disc_facts.subspan(it->facts);
    if (4ULL * facts[0] >= facts.size())
      return false;
    if (m_aot->block_log.is_open())
      AotLogBlock(key);
    return AotInstall(em_address, it->code, facts.subspan(1, 4 * static_cast<size_t>(facts[0])),
                      module, base);
  }
  const auto [lo, hi] = m_aot->image_blocks.equal_range(key);
  if (lo == hi)
    return false;
  const std::vector<u32> hooks = AotBlockHooks();
  for (auto it = lo; it != hi; ++it)
  {
    const ImageBlock& ib = it->second;
    if (ib.nops != code_block.m_num_instructions || 2 * ib.nhooks != hooks.size() ||
        !std::equal(hooks.begin(), hooks.end(), ib.hooks))
      continue;
    bool same = true;
    for (u32 i = 0; i < ib.nops && same; i++)
      same = ib.ops[2 * i] == m_code_buffer[i].address &&
             ib.ops[2 * i + 1] == m_code_buffer[i].inst.hex;
    if (same && AotInstall(em_address, ib.code_off, {ib.facts, 4 * ib.nfacts}, -1, 0))
      return true;
  }
  return false;
}

bool JitArm64::AotInstall(u32 em_address, u32 code_offset, std::span<const u32> facts, s32 module,
                          u32 base)
{
  if (!AotFactsHold(facts, em_address))
  {
    m_aot->stats.fact_refusals++;
    return false;
  }
  if (code_offset >= m_aot->image_code_size ||
      (module >= 0 && !AotPlaceModule(static_cast<u32>(module), base)))
    return false;
  JitBlock* b = blocks.AllocateBlock(em_address);
  b->aot_module = module;
  b->normalEntry = const_cast<u8*>(m_aot->image_code + code_offset);
  b->near_begin = b->near_end = b->far_begin = b->far_end = nullptr;
  blocks.FinalizeBlock(*b, false, code_block, m_code_buffer);
  AotLink(*b);
  m_aot->stats.installs++;
  return true;
}

// The HLE hooks at the ops of the block just analyzed: (address, hook index) pairs.
std::vector<u32> JitArm64::AotBlockHooks() const
{
  std::vector<u32> hooks;
  for (u32 i = 0; i < code_block.m_num_instructions; i++)
  {
    const u32 address = m_code_buffer[i].address;
    if (const u32 index = HLE::GetHookByFunctionAddress(m_ppc_symbol_db, address))
      hooks.insert(hooks.end(), {address, index});
  }
  return hooks;
}

// A block's code as hex words, to stderr (DOLPHIN_AOT_CORRUPT names it in a shape run, which
// changes nothing there; a diagnostic for a block an emit says differs).
void JitArm64::AotDumpCode(const char* what, const u8* code, size_t len)
{
  fprintf(stderr, "JitArm64 AOT code %s:", what);
  for (size_t i = 0; i + 4 <= len; i += 4)
  {
    u32 inst;
    memcpy(&inst, code + i, 4);
    fprintf(stderr, " %08x", inst);
  }
  fputc('\n', stderr);
}

// shape: one compiled block's record.
void JitArm64::AotLogBlock(const JitBlock& b)
{
  m_aot->stats.compiled++;
  const u8* code = b.normalEntry;
  const size_t len = static_cast<size_t>(b.near_end - b.normalEntry);
  if (m_aot->imports.unresolved_in_unit)
    m_aot->stats.unresolved_blocks++;
  const std::vector<u32> hooks = AotBlockHooks();
  const std::vector<u32>& facts = m_aot->facts;
  fprintf(m_aot->log, "B %08x %x %u %zu %016" PRIx64 " %u %zu %zu", b.effectiveAddress,
          b.feature_flags, code_block.m_num_instructions, len, Fnv64(code, len),
          m_aot->imports.unresolved_in_unit, hooks.size() / 2, facts.size() / 4);
  for (u32 i = 0; i < code_block.m_num_instructions; i++)
    fprintf(m_aot->log, " %08x:%08x", m_code_buffer[i].address, m_code_buffer[i].inst.hex);
  for (size_t i = 0; i < hooks.size(); i += 2)
    fprintf(m_aot->log, " %08x:%x", hooks[i], hooks[i + 1]);
  for (size_t i = 0; i < facts.size(); i += 4)
    fprintf(m_aot->log, " %x:%08x:%x:%x", facts[i], facts[i + 1], facts[i + 2], facts[i + 3]);
  fputc('\n', m_aot->log);
  if (GetSettings().corrupt == b.effectiveAddress)
    AotDumpCode("shape", code, len);
}

void JitArm64::AotReport()
{
  const auto& s = m_aot->stats;
  fprintf(stderr,
          "JitArm64 AOT stats: %" PRIu64 " compiled (%" PRIu64
          " with an unresolved host address), %" PRIu64 " installed, %" PRIu64 " missed, %" PRIu64
          " interpreted; %zu links, %" PRIu64 " unlinked; %" PRIu64
          " image blocks whose facts did not hold; %" PRIu64
          " exits that skip a wait; %" PRIu64 " module moves\n",
          s.compiled, s.unresolved_blocks, s.installs, s.misses, s.interp_blocks,
          m_aot->link_keys.size(), s.unlinks, s.fact_refusals, s.waits, s.module_moves);
}

void JitArm64::AotShutdown()
{
  JitArm64Aot::s_live.store(nullptr);
  m_mmu.SetAotForm(false);
  AotReport();
  VMReport("at end of run");
  if (m_aot->log)
    fclose(m_aot->log);
  if (m_aot_ci)
  {
    blocks.SetShadowCache(nullptr);
    m_aot_ci->Shutdown();
    m_aot_ci.reset();
  }
}

// What an image's code and the Cached Interpreter that runs its misses must share, checked on the
// machine as it stands (an emit runs it first and writes no image if it fails, so no image is
// made by a build without it): a block only the Cached Interpreter holds, compiled here at the
// PC, has its cache lines set in the block bitset compiled dcbx code tests (JitArm64::dcbx calls
// for an invalidation only where that bit is set), and an invalidation of its line destroys it.
// Without the first, a compiled dcbf or icbi over rewritten code left the interpreter's blocks of
// the old code to run (retro-trainer RT-123: Sin & Punishment: Star Successor froze in Stage 2,
// whose module is loaded where Stage 1's was).
bool JitArm64::AotSelfTest(std::string* why)
{
  const u32 pc = m_ppc_state.pc;
  const auto translated = m_mmu.JitCache_TranslateAddress(pc);
  if (!translated.valid)
  {
    *why = fmt::format("the PC {:08x} does not translate", pc);
    return false;
  }
  const u32 line = translated.address / 32;
  const auto in_bitset = [&] { return (blocks.GetBlockBitSet()[line / 32] >> (line % 32) & 1) != 0; };
  CachedInterpreter ci(m_system);
  ci.SetJitTiming(this);
  ci.Init();
  blocks.SetShadowCache(ci.GetBlockCache());
  bool ok = true;
  const auto held = [&] {
    return ci.GetBlockCache()->GetBlockFromStartAddress(pc, m_ppc_state.feature_flags) != nullptr;
  };
  if (in_bitset())
  {
    *why = fmt::format("the block bitset already holds the line of {:08x}, so nothing is tested", pc);
    ok = false;
  }
  if (ok)
  {
    ci.Jit(pc);
    if (!held())
    {
      *why = fmt::format("the Cached Interpreter compiled no block at {:08x}", pc);
      ok = false;
    }
    else if (!in_bitset())
    {
      *why = fmt::format("a block only the Cached Interpreter holds, at {:08x}, is not in the block "
                         "bitset compiled dcbx code tests: a compiled dcbf or icbi of its line "
                         "would leave it to run",
                         pc);
      ok = false;
    }
  }
  if (ok)
  {
    m_system.GetJitInterface().InvalidateICacheLine(pc);
    if (held() || in_bitset())
    {
      *why = fmt::format("an invalidation of the line of {:08x} left the Cached Interpreter's "
                         "block ({}) or its bit ({})",
                         pc, held(), in_bitset());
      ok = false;
    }
  }
  blocks.SetShadowCache(nullptr);
  ci.Shutdown();
  return ok;
}

// emit: compile each distinct logged block from its logged words, check it against the shape
// run's, copy it into the image, free its space, and at the end write the image and exit (0, or 3
// when a block differs or holds a host address); AotSelfTest first, which also exits 3. With DOLPHIN_AOT_FROM the records are an earlier
// image's (JitArm64_Aot.h): what stands for the shape run's code is that image's. With a log too,
// the image is grown by the log of a shape run seeded from it ("Growing an image", above): the
// image's records first, then the log's.
void JitArm64::AotEmit()
{
  const Settings& cfg = GetSettings();
  if (std::string why; !AotSelfTest(&why))
  {
    fprintf(stderr, "JitArm64 AOT emit: self-test failed, no image written: %s\n", why.c_str());
    std::exit(3);
  }
  fprintf(stderr, "JitArm64 AOT emit: self-test passed (the Cached Interpreter's blocks are in "
                  "the block bitset, and invalidated with it)\n");
  if (m_aot->from_disc)
    AotEmitDisc();
  const bool from_image = !cfg.from.empty();
  // an image grown by a log: both sources of records
  const bool grown = from_image && !cfg.log.empty();
  std::ifstream in(cfg.log);
  if ((!from_image || grown) && !in)
  {
    fprintf(stderr, "JitArm64 AOT emit: cannot read %s\n", cfg.log.c_str());
    std::exit(2);
  }
  struct Rec
  {
    u32 ea, ff, nops;
    size_t len;
    u64 hash;
    u32 unresolved, nhooks, nfacts;
    std::vector<u32> ops, hooks, facts;
    bool of_image = false;  // its len and hash are an image's code's, not a shape run's
  };
  std::vector<Rec> recs;
  std::map<std::tuple<u32, u32, std::vector<u32>, std::vector<u32>, std::vector<u32>>, size_t> seen;
  u32 dup_differs = 0, routines_differ = 0, malformed = 0, r_lines = 0, s_lines = 0, line_no = 0;
  std::string line;
  // The records of an earlier image (DOLPHIN_AOT_FROM), in its order: its links, then each block
  // with the length and hash of the code it holds, as a log's record has the shape run's.
  auto read_image = [&] {
    std::vector<u8> ocode;
    if (std::ifstream f(cfg.from + ".code", std::ios::binary); f)
      ocode.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    MetaFile ometa;
    if (ocode.empty() || !ReadMeta(cfg.from, &ometa))
    {
      fprintf(stderr, "JitArm64 AOT emit: cannot read the image %s.code and .meta\n", cfg.from.c_str());
      std::exit(2);
    }
    const ImageHeader& got = ometa.header;
    // Another form's or game's blocks are not this build's records
    if (!AotSameForm(reinterpret_cast<const u8*>(&got)) || got.code_size != ocode.size())
    {
      fprintf(stderr, "JitArm64 AOT emit: the image %s is not of this form and game\n",
              cfg.from.c_str());
      routines_differ++;
      return;
    }
    const std::vector<u32>& words = ometa.words;
    const size_t nwords = words.size();
    size_t w = 0;
    auto have = [&](u64 n) { return nwords - w >= n; };
    if (!have(2 + R_COUNT) || words[1] != R_COUNT || words[0] != m_aot->routines_size ||
        words[0] > ocode.size() || memcmp(ocode.data(), m_aot->routines_begin, words[0]))
    {
      fprintf(stderr, "JitArm64 AOT emit: the routines differ from the image's\n");
      routines_differ++;
      return;
    }
    for (u32 i = 0; i < R_COUNT; i++)
      if (words[2 + i] != static_cast<u32>(m_aot->routines[i] - m_aot->routines_begin))
        routines_differ++;
    std::vector<u64> keys;
    w = MetaLinks(words, &keys);
    if (!w)
    {
      malformed++;
      return;
    }
    for (const u64 key : keys)
      if (!AotAddLink(key))
        malformed++;
    m_aot->seed_links = m_aot->link_keys.size();
    for (u32 i = 0; i < got.nblocks; i++)
    {
      if (!have(7) || !have(7 + 2ULL * words[w + 2] + 2ULL * words[w + 3] + 4ULL * words[w + 4]) ||
          static_cast<u64>(words[w + 5]) + words[w + 6] > ocode.size())
      {
        fprintf(stderr, "JitArm64 AOT emit: the image's meta ends inside block %u\n", i);
        malformed++;
        return;
      }
      Rec r;
      r.ea = words[w];
      r.ff = words[w + 1];
      r.nops = words[w + 2];
      r.nhooks = words[w + 3];
      r.nfacts = words[w + 4];
      r.len = words[w + 6];
      r.hash = Fnv64(ocode.data() + words[w + 5], r.len);
      r.unresolved = 0;
      r.of_image = true;
      w += 7;
      r.ops.assign(words.begin() + w, words.begin() + w + 2 * r.nops);
      w += 2 * r.nops;
      r.hooks.assign(words.begin() + w, words.begin() + w + 2 * r.nhooks);
      w += 2 * r.nhooks;
      r.facts.assign(words.begin() + w, words.begin() + w + 4 * r.nfacts);
      w += 4 * r.nfacts;
      if (!seen.emplace(std::make_tuple(r.ea, r.ff, r.ops, r.hooks, r.facts), recs.size()).second)
        malformed++;  // an image holds each block once
      else
        recs.push_back(std::move(r));
    }
    if (w != nwords)
      malformed++;
  };
  if (from_image)
    read_image();
  const size_t image_blocks = recs.size();
  // Each line whole: a record cut short (a shape run that did not end) or with anything after its
  // fields is malformed, never read as far as it goes.
  auto parse_record = [](const char* p, Rec* r) {
    int n = 0;
    if (sscanf(p, "B %x %x %u %zu %" SCNx64 " %u %u %u%n", &r->ea, &r->ff, &r->nops, &r->len,
               &r->hash, &r->unresolved, &r->nhooks, &r->nfacts, &n) != 8)
      return false;
    p += n;
    auto pairs = [&p](std::vector<u32>* out, u32 count) {
      out->resize(2 * static_cast<size_t>(count));
      for (u32 i = 0; i < count; i++)
      {
        int m = 0;
        if (sscanf(p, " %x:%x%n", &(*out)[2 * i], &(*out)[2 * i + 1], &m) != 2)
          return false;
        p += m;
      }
      return true;
    };
    if (!pairs(&r->ops, r->nops) || !pairs(&r->hooks, r->nhooks))
      return false;
    r->facts.resize(4 * static_cast<size_t>(r->nfacts));
    for (u32 i = 0; i < r->nfacts; i++)
    {
      int m = 0;
      u32* f = &r->facts[4 * i];
      if (sscanf(p, " %x:%x:%x:%x%n", &f[0], &f[1], &f[2], &f[3], &m) != 4)
        return false;
      p += m;
    }
    return strspn(p, " \r") == strlen(p);
  };
  while ((!from_image || grown) && std::getline(in, line))
  {
    line_no++;
    if (line.starts_with("S "))
    {
      // The links the log's shape run was seeded with: this image's, or the log's L lines number
      // other slots than its blocks' code holds
      size_t count;
      u64 hash;
      int n = 0;
      s_lines++;
      if (sscanf(line.c_str(), "S %zu %" SCNx64 "%n", &count, &hash, &n) != 2 ||
          strspn(line.c_str() + n, " \r") != line.size() - n)
      {
        fprintf(stderr, "JitArm64 AOT emit: line %u: a malformed S line\n", line_no);
        malformed++;
      }
      else if (!grown)
      {
        fprintf(stderr, "JitArm64 AOT emit: line %u: the log's shape run was seeded from an image "
                        "(%zu links): name that image in DOLPHIN_AOT_FROM\n",
                line_no, count);
        malformed++;
      }
      else if (count != m_aot->seed_links || hash != LinksHash(m_aot->link_keys, m_aot->seed_links))
      {
        fprintf(stderr, "JitArm64 AOT emit: line %u: the log's shape run was not seeded from the "
                        "image %s (%zu links seeded, the image has %zu)\n",
                line_no, cfg.from.c_str(), count, m_aot->seed_links);
        malformed++;
      }
      continue;
    }
    if (line.starts_with("L "))
    {
      u32 k, ea, ff;
      int n = 0;
      if (sscanf(line.c_str(), "L %u %x %x%n", &k, &ea, &ff, &n) != 3 ||
          strspn(line.c_str() + n, " \r") != line.size() - n || k != m_aot->link_keys.size())
      {
        fprintf(stderr, "JitArm64 AOT emit: line %u: a malformed or out-of-order L line\n", line_no);
        malformed++;
      }
      else if (!AotAddLink(AotKey(ea, ff)))
      {
        fprintf(stderr, "JitArm64 AOT emit: line %u: link %u %s\n", line_no, k,
                k == LINKS_MAX ? "is past the table's LINKS_MAX" : "repeats an earlier link");
        malformed++;
      }
      continue;
    }
    if (line.starts_with("R "))
    {
      size_t size, nimports;
      u64 hash, ihash, ahash;
      int n = 0;
      r_lines++;
      if (sscanf(line.c_str(), "R %zu %" SCNx64 " %zu %" SCNx64 " %" SCNx64 "%n", &size, &hash,
                 &nimports, &ihash, &ahash, &n) != 5 ||
          strspn(line.c_str() + n, " \r") != line.size() - n)
      {
        fprintf(stderr, "JitArm64 AOT emit: line %u: a malformed R line\n", line_no);
        malformed++;
      }
      else if (size != m_aot->routines_size || hash != Fnv64(m_aot->routines_begin, size) ||
               nimports != m_aot->imports.names.size() || ihash != AotImportsHash() ||
               ahash != AotAbiHash())
      {
        fprintf(stderr, "JitArm64 AOT emit: the routines or imports differ from the shape run's\n");
        routines_differ++;
      }
      continue;
    }
    Rec r;
    if (!parse_record(line.c_str(), &r))
    {
      fprintf(stderr, "JitArm64 AOT emit: line %u: not a whole R or B record\n", line_no);
      malformed++;
      continue;
    }
    auto [it, fresh] =
        seen.emplace(std::make_tuple(r.ea, r.ff, r.ops, r.hooks, r.facts), recs.size());
    if (!fresh)
    {
      const Rec& first = recs[it->second];
      if (first.hash != r.hash || first.len != r.len)
      {
        // growing: a block of the image the log's run compiled to other code than the image holds
        if (first.of_image && dup_differs < 10)
          fprintf(stderr, "JitArm64 AOT emit: line %u: %08x compiled to %zu bytes in the log's "
                          "shape run, and the image holds %zu (or other code of that length)\n",
                  line_no, r.ea, r.len, first.len);
        dup_differs++;
      }
      continue;
    }
    recs.push_back(std::move(r));
  }
  // The R line is what ties the log to this build's routines and imports: a log without one is
  // checked against nothing
  if ((!from_image || grown) && r_lines != 1)
  {
    fprintf(stderr, "JitArm64 AOT emit: the log has %u R lines, not 1\n", r_lines);
    malformed++;
  }
  // A log grown onto an image names the image's links once: without its S line the run numbered
  // its links from slot 0, the image's own slots
  if (grown && s_lines != 1)
  {
    fprintf(stderr, "JitArm64 AOT emit: the log has %u S lines, not 1: its shape run was not "
                    "seeded from the image (DOLPHIN_AOT_FROM in the shape run too)\n",
            s_lines);
    malformed++;
  }
  // An op compiled otherwise than the image's build compiled it is a re-emit's business: a block
  // of the image the seeded run compiled again would differ from the image for that alone
  if (grown && !cfg.changed.empty())
  {
    fprintf(stderr, "JitArm64 AOT emit: DOLPHIN_AOT_CHANGED with a log: re-emit the image for "
                    "this build first, then grow it\n");
    malformed++;
  }

  std::vector<u8> code(m_aot->routines_begin, m_aot->routines_begin + m_aot->routines_size);
  std::vector<u32> meta_blocks;
  u32 differs = 0, unresolved = 0, failed = 0, changed = 0;
  // from an image: a block whose code may differ from the image's, since it holds an op
  // DOLPHIN_AOT_CHANGED names
  auto holds_changed_op = [&cfg](const Rec& r) {
    for (u32 i = 0; i < r.nops; i++)
      for (const auto& [mask, value] : cfg.changed)
        if ((r.ops[2 * i + 1] & mask) == value)
          return true;
    return false;
  };
  const u32 saved_ff = m_ppc_state.feature_flags;
  for (const Rec& r : recs)
  {
    std::unordered_map<u32, u32> words, hooks;
    for (u32 i = 0; i < r.nops; i++)
      words.emplace(r.ops[2 * i], r.ops[2 * i + 1]);
    for (u32 i = 0; i < r.nhooks; i++)
      hooks.emplace(r.hooks[2 * i], r.hooks[2 * i + 1]);
    m_ppc_state.feature_flags = static_cast<CPUEmuFeatureFlags>(r.ff);
    m_mmu.SetAotFetchOverride(&words);
    HLE::SetAotHookOverride(&hooks);
    m_aot_last_block = nullptr;
    m_aot->emit_facts = &r.facts;
    m_aot->emit_fact = 0;
    m_aot->emit_facts_differ = false;
    Jit(r.ea, false);
    m_aot->emit_facts = nullptr;
    // every fact the compile asked was the log's, in order, and it asked them all
    const bool facts_differ = m_aot->emit_facts_differ || m_aot->facts != r.facts;
    m_mmu.SetAotFetchOverride(nullptr);
    HLE::SetAotHookOverride(nullptr);
    const JitBlock* b = m_aot_last_block;
    if (!b)
    {
      fprintf(stderr, "JitArm64 AOT emit: %08x did not compile\n", r.ea);
      failed++;
      continue;
    }
    u8* bcode = b->normalEntry;
    const size_t len = static_cast<size_t>(b->near_end - b->normalEntry);
    if (cfg.corrupt == r.ea)
    {
      // ADD (immediate, 32-bit): its immediate +1, the red receipt's one wrong instruction
      for (size_t i = 0; i + 4 <= len; i += 4)
      {
        u32 inst;
        memcpy(&inst, bcode + i, 4);
        if ((inst & 0xFF800000) == 0x11000000 && ((inst >> 10) & 0xFFF) < 0xFFF)
        {
          inst += 1 << 10;
          memcpy(bcode + i, &inst, 4);
          fprintf(stderr, "JitArm64 AOT emit: corrupted %08x at +%zu\n", r.ea, i);
          break;
        }
      }
    }
    else if (r.of_image && !m_aot->imports.unresolved_in_unit && !facts_differ &&
             (len != r.len || Fnv64(bcode, len) != r.hash) && holds_changed_op(r))
    {
      changed++;
    }
    else if (len != r.len || Fnv64(bcode, len) != r.hash || m_aot->imports.unresolved_in_unit ||
             r.unresolved || facts_differ)
    {
      AotDumpCode("emit", bcode, len);
      if (m_aot->imports.unresolved_in_unit || r.unresolved)
        unresolved++;
      else
        differs++;
      fprintf(stderr, "JitArm64 AOT emit: %08x differs from the %s (%zu bytes against %zu%s)\n",
              r.ea, r.of_image ? "image's" : "shape run's", len, r.len,
              facts_differ ? "; its facts differ" : "");
    }
    const u32 off = static_cast<u32>(code.size());
    code.insert(code.end(), bcode, bcode + len);
    meta_blocks.insert(meta_blocks.end(),
                       {r.ea, r.ff, r.nops, r.nhooks, r.nfacts, off, static_cast<u32>(len)});
    meta_blocks.insert(meta_blocks.end(), r.ops.begin(), r.ops.end());
    meta_blocks.insert(meta_blocks.end(), r.hooks.begin(), r.hooks.end());
    meta_blocks.insert(meta_blocks.end(), r.facts.begin(), r.facts.end());
    // Copied out, so its space is free for the next record: an image holds any number of blocks,
    // never only what fits the code regions at once (the code is a function of the record alone,
    // never of where it is compiled, or no image would match its shape run)
    EraseSingleBlock(*b);
  }
  m_ppc_state.feature_flags = static_cast<CPUEmuFeatureFlags>(saved_ff);

  const std::vector<u8> meta =
      AotImageMeta(&code, IMAGE_VERSION, static_cast<u32>(recs.size()), meta_blocks);
  if (m_aot->stats.link_misses)
    fprintf(stderr, "JitArm64 AOT emit: %" PRIu64 " exits to a link the log does not name\n",
            m_aot->stats.link_misses);
  const bool bad = differs || unresolved || failed || dup_differs || routines_differ || malformed ||
                   m_aot->stats.link_misses;
  fprintf(stderr,
          "JitArm64 AOT emit: %zu blocks (%u duplicate records compiled differently, %u malformed "
          "lines), %zu bytes of code (routines %zu); %u differ from the %s, %u hold a "
          "host address, %u failed\n",
          recs.size(), dup_differs, malformed, code.size(), m_aot->routines_size, differs,
          grown ? "image's or the shape run's" : from_image ? "image's" : "shape run's", unresolved,
          failed);
  if (grown)
  {
    fprintf(stderr,
            "JitArm64 AOT emit: grown from %s: its %zu blocks and %zu links, then %zu blocks and "
            "%zu links of the log\n",
            cfg.from.c_str(), image_blocks, m_aot->seed_links, recs.size() - image_blocks,
            m_aot->link_keys.size() - m_aot->seed_links);
  }
  if (from_image)
  {
    fprintf(stderr,
            "JitArm64 AOT emit: from %s: %u blocks hold an op DOLPHIN_AOT_CHANGED names and "
            "differ from its code%s\n",
            cfg.from.c_str(), changed,
            bad || cfg.corrupt ? "" : "; every other block is its code, byte for byte");
  }
  if (!bad || cfg.corrupt)
    AotWriteImage(code, meta);
  fflush(stderr);
  std::_Exit(bad && !cfg.corrupt ? 3 : 0);
}

std::vector<u8> JitArm64::AotImageMeta(std::vector<u8>* code, u32 version, u32 nblocks,
                                       const std::vector<u32>& records)
{
  const Settings& cfg = GetSettings();
  remove((cfg.image + ".code").c_str());
  remove((cfg.image + ".meta").c_str());
  const u32 stubs_off = static_cast<u32>(code->size());
  if (version != DISC_IMAGE_VERSION)
  {
    code->resize(code->size() + size_t{LINK_STUB_SIZE} * m_aot->link_keys.size());
    for (u32 k = 0; k < m_aot->link_keys.size(); k++)
      AotEmitLinkStub(code->data() + stubs_off + LINK_STUB_SIZE * k, k);
  }

  std::vector<u8> meta(sizeof(ImageHeader));
  u8 core_uuid[16];
  if ((!cfg.core_uuid.empty() && !ParseHex16(cfg.core_uuid, core_uuid)) ||
      !AotHeader(meta.data(), version, nblocks, static_cast<u32>(code->size()),
                 cfg.core_uuid.empty() ? nullptr : core_uuid))
  {
    fprintf(stderr, "JitArm64 AOT emit: no LC_UUID, or DOLPHIN_AOT_CORE_UUID is not one\n");
    std::exit(2);
  }
  std::vector<u32> body = {static_cast<u32>(m_aot->routines_size), R_COUNT};
  for (u32 i = 0; i < R_COUNT; i++)
    body.push_back(static_cast<u32>(m_aot->routines[i] - m_aot->routines_begin));
  body.push_back(static_cast<u32>(m_aot->link_keys.size()));
  for (const u64 key : m_aot->link_keys)
    body.insert(body.end(), {static_cast<u32>(key), static_cast<u32>(key >> 32)});
  body.push_back(stubs_off);
  body.insert(body.end(), records.begin(), records.end());
  const u8* bb = reinterpret_cast<const u8*>(body.data());
  meta.insert(meta.end(), bb, bb + 4 * body.size());
  return meta;
}

void JitArm64::AotWriteImage(const std::vector<u8>& code, const std::vector<u8>& meta)
{
  const std::string& image = GetSettings().image;
  const std::string code_path = image + ".code", meta_path = image + ".meta";
  FILE* c = fopen(code_path.c_str(), "wb");
  FILE* m = fopen(meta_path.c_str(), "wb");
  if (!c || !m || fwrite(code.data(), 1, code.size(), c) != code.size() ||
      fwrite(meta.data(), 1, meta.size(), m) != meta.size())
  {
    fprintf(stderr, "JitArm64 AOT emit: cannot write %s\n", image.c_str());
    std::_Exit(2);
  }
  fclose(c);
  fclose(m);
  fprintf(stderr, "JitArm64 AOT emit: wrote %s and %s\n", code_path.c_str(), meta_path.c_str());
}
