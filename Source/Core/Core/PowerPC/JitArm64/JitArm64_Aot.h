// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// JitArm64's AOT form (retro-trainer PLAN-handheld HH-34): a game's blocks compiled on the Mac into
// code that holds no host address, so a dylib of them runs where nothing may be written and then
// executed. retro-trainer's cores/README.md, "AOT images", says how an image is made and shipped;
// JitArm64_Aot.cpp's header comment is the format's home. This comment is the modes' home.
//
// The modes (JitArm64Aot::Configure; DolphinLibretro/Boot.cpp's ConfigureAot sets them). The Mac's
// tooling names one in DOLPHIN_AOT, with DOLPHIN_AOT_IMAGE, DOLPHIN_AOT_LOG, DOLPHIN_AOT_CORE_UUID
// and DOLPHIN_AOT_CORRUPT (Settings, below); without DOLPHIN_AOT, the frontend's private core
// option rt_aot_image names an image, run in interp, and what the core did with it goes back to
// the frontend (TakeReport). Any mode runs JitArm64 with vertices loaded by VertexLoaderColumns
// (the vertex loader JIT is the other writer of code), with FPRF on, and maps no fastmem arena.
// - shape: the JIT, emitting AOT-shaped code (below) from its usual MAP_JIT cache, logging each
//   block it compiles: its key, the guest words its compile read, its facts, its code's length
//   and hash, and each link slot as it is assigned; with DOLPHIN_AOT_FROM, seeded with that
//   image's links in their slots, so its log grows the image (JitArm64_Aot.cpp, "Growing an
//   image": the emit then takes DOLPHIN_AOT_FROM and DOLPHIN_AOT_LOG, the image's records and
//   then the log's);
// - emit: runs AotSelfTest first (what the image's code and the interpreter of its misses must
//   share; it writes no image if that fails), then, with neither DOLPHIN_AOT_LOG nor
//   DOLPHIN_AOT_FROM, compiles every block the game's code files can form (JitArm64_AotDisc.cpp:
//   how a new image is made); or re-compiles each logged block from its logged
//   words into plain memory, one at a time (so
//   a log of any size, never only what the code regions hold), checks each is byte for byte the
//   code the shape run compiled, writes <image>.code and <image>.meta, and exits;
//   with DOLPHIN_AOT_FROM, the records are an earlier image's of the same form and game (its
//   meta holds every block's words, hooks, facts and links), so a change to the core that leaves
//   the form alone needs no shape run: each block must re-compile to the code that image holds,
//   which its own emit checked against its shape run, but for the blocks holding an op
//   DOLPHIN_AOT_CHANGED names, whose code is meant to differ;
// - load: maps no code cache; the shared routines and the blocks come from the image's dylib, a
//   block installed where the JIT would have compiled it once its words and facts are checked; a
//   miss stops;
// - interp: load, with a miss run by the Cached Interpreter, charged as the JIT charges and
//   leaving the guest state the image's code would (JitTiming.h; the gather pipe written as
//   MMIO by both, or by an image from the disc to the same end), so a run's results do not depend on
//   which blocks its image holds: the interpreter's blocks invalidated with JitArm64's and their
//   cache lines set in the block bitset compiled dcbx tests (JitCache.h, SetShadowCache), FPSCR's
//   exception, FR and FI bits untouched by a float op the
//   JIT compiles, a compare's or record form's SO bit equal to its LT, psq_st's float rounded
//   and a NaN's sign, as made and under fabs and fneg, each as JitArm64's code has it. Measured on
//   Sin & Punishment: Star Successor (retro-trainer PLAN RT-123): 1600 frames all interpreted, RAM
//   and pictures equal to shape's on every frame. Known to part still: a guest that enables FPSCR's
//   VE or ZE (Interpreter withholds a result JitArm64 writes), and psq_st of a NaN or denormal
//   from a register JitArm64 holds as doubles (Interpreter_LoadStorePaired.cpp).
// - check: every block of an image made from the disc against the Cached Interpreter, from made-up
//   states, then exits (JitArm64_AotCheck.cpp).
//
// AOT-shaped code: every host address through PowerPCState::aot_imports (Arm64Gen's
// AotImportResolver: pointers, calls, branches to the routines); no far code (it is emitted inline
// and branched over); blocks linked through a table, never by patching code ("Links"); no BLR
// optimization, fastmem, speculative constants, or gather pipe or MMIO specializations
// (MMU::SetAotForm); a loop of two blocks that only waits has its whole turns skipped ("Waits"). A
// block's code is a function of its words, its feature flags, the HLE hooks at its ops and its
// facts ("Facts") alone (sections of JitArm64_Aot.cpp). The blocks of an image from the disc have a
// form of their own beyond that, far code, predicted returns and stores to the gather pipe among it:
// JitArm64_AotForm.cpp.

#pragma once

#include <array>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Common/Arm64Emitter.h"
#include "Common/CommonTypes.h"

namespace JitArm64Aot
{
enum class Mode
{
  Off,
  Shape,
  Emit,
  Load,
  Interp,
  Check,
};

struct Settings
{
  Mode mode = Mode::Off;
  std::string image;      // DOLPHIN_AOT_IMAGE; emit: the prefix it writes; load, interp: the dylib
  std::string log;        // DOLPHIN_AOT_LOG; shape: the block log it writes; emit: the one it reads
  std::string core_uuid;  // DOLPHIN_AOT_CORE_UUID; emit: the LC_UUID of the build that will load
                          // the image (the emitting build's own when empty)
  u32 corrupt = 0;  // DOLPHIN_AOT_CORRUPT (hex); emit: this block's code gets one instruction
                    // changed (a red receipt)
  std::string disc;  // the game's; emit with neither a log nor an earlier image: what to compile is
                     // found in its code files (JitArm64_AotDisc.cpp)
  std::string from;  // DOLPHIN_AOT_FROM; emit: an earlier image's prefix (<from>.code and
                     // <from>.meta), whose blocks and links are the records instead of a log's,
                     // or, with a log, before its; shape: the image whose links seed the run
  std::string order;       // DOLPHIN_AOT_ORDER; emit from the disc: the blocks to lay first, a key a
                           // line in hex (JitArm64_AotDisc.cpp, "The order")
  std::string log_blocks;  // DOLPHIN_AOT_LOG_BLOCKS; interp: where such lines are written
  // DOLPHIN_AOT_CHANGED ("mask:value,..." in hex); emit from an image: an op whose code this
  // build compiles otherwise than the image's did ((word & mask) == value)
  std::vector<std::pair<u32, u32>> changed;
};

// "shape", "emit", "load", "interp"; false for anything else.
bool ParseMode(const char* text, Mode* mode);
void Configure(const Settings& settings);
const Settings& GetSettings();
inline bool Active()
{
  return GetSettings().mode != Mode::Off;
}
// A load or interp init's decision about its image: admitted, and its line saying so (the image
// and its blocks, or why it was refused). Report is called on the CPU thread; TakeReport gives a
// decision once, to the frontend's thread (DolphinLibretro's retro_run).
void Report(bool admitted, std::string detail);
bool TakeReport(bool* admitted, std::string* detail);

// What the admitted image's run has counted so far, for the frontend's log of each run's end
// (DolphinLibretro's rt_aot_counts): the image's blocks installed, the distinct blocks it
// lacked, and the block runs interpreted for those. False while no image is admitted. Read on
// the CPU thread, which under an image is the frontend's (one CPU thread).
struct Counts
{
  u64 installed, missed, interpreted;
};
bool LiveCounts(Counts* counts);

// The two formats of an image's records: made from runs (JitArm64_Aot.cpp's header comment), and
// from the disc (JitArm64_AotDisc.cpp, "The records"). The version stands for the form of the code
// too: a core refuses an image whose exits, returns or shared code are not as its own compiler
// makes them, so a change to those takes a new one.
constexpr u32 IMAGE_VERSION = 3;
constexpr u32 DISC_IMAGE_VERSION = 7;

// The routine entry points an image carries, in order (offsets from the image's code start): the
// named routines (JitArm64::AotRoutines), then the quantized loads and stores, 4 tables of 8
// (paired load, single load, paired store, single store).
constexpr u32 R_QUANTIZED = 14;
constexpr u32 R_COUNT = R_QUANTIZED + 32;

// The link table (JitArm64_Aot.cpp, "Links"): LINKS_GROUPS import slots, each the base of
// LINKS_GROUP entries, so an exit reaches its entry with two loads, the first off PPC_REG.
constexpr u32 LINKS_GROUP = 4096;
constexpr u32 LINKS_GROUPS = 64;
constexpr u32 LINKS_MAX = LINKS_GROUP * LINKS_GROUPS;
// Each link's stub, its slot's value while its block is not there: DISPATCHER_PC = the link's
// address, then the dispatcher's lookup (4 instructions). (An image from the disc has none.)
constexpr u32 LINK_STUB_SIZE = 16;

// A block's, or a link's, key: its address and the feature flags it runs under. A module's
// (JitArm64_AotModules.cpp): its offset in the module, and ModuleFlags for the flags.
constexpr u64 AotKey(u32 ea, u32 feature_flags)
{
  return static_cast<u64>(feature_flags) << 32 | ea;
}

constexpr u32 ModuleFlags(u32 module, u32 feature_flags)
{
  return (module + 1) << 8 | feature_flags;
}
// The module of a key's or a block record's flags, or -1.
constexpr s32 ModuleOf(u32 flags)
{
  return static_cast<s32>(flags >> 8) - 1;
}

// The most an image's return stack holds, in bytes, 16 an entry (JitArm64_AotForm.cpp, "The returns"): 1,024 calls deep.
constexpr u32 RETURN_STACK_SIZE = 16384;

// ELF's PowerPC relocation types (the RSO's too)
enum : u32
{
  R_PPC_ADDR32 = 1,
  R_PPC_ADDR16_LO = 4,
  R_PPC_ADDR16_HI = 5,
  R_PPC_ADDR16_HA = 6,
  R_PPC_REL24 = 10,
  R_PPC_REL14 = 11,
};

// One word of a module's code its loader rewrote: the word's offset, the relocation's ELF type
// (R_PPC_ADDR32 and its halves, REL24, REL14), and its target, an offset in the module unless
// `absolute`.
struct ModuleReloc
{
  u32 at, type, absolute, value;
};

// A code file of the disc the game loads where its heap has room: its text, as the file holds it.
struct Module
{
  u32 text = 0, nwords = 0;  // the text's offset in the module, and its words
  const u32* words = nullptr;
  const ModuleReloc* relocs = nullptr;  // by offset
  u32 nrelocs = 0;
  // Where it is loaded, once found
  bool placed = false;
  u32 base = 0;
  u32 moves = 0;

  bool Holds(u32 offset) const { return offset >= text && offset - text < 4 * nwords; }
  const ModuleReloc* RelocAt(u32 offset) const;
  // The word at `offset` of the module loaded at `at_base`
  u32 WordAt(u32 offset, u32 at_base) const;
  // Whether each of its relocated branches reaches its target from there: past a branch's reach a
  // word holds another target, and no game loads it so
  bool BranchesReach(u32 at_base) const;
};

// Whether the compiler and the loader can take a module, whatever it was read from.
bool CheckModule(const Module& m);

// A run of a module's words that nothing rewrites and that occurs once in the game's code
struct ModuleAnchor
{
  u32 module, offset;
};
constexpr u32 ANCHOR_WORDS = 6;
u64 AnchorHash(const u32* words);

class Imports final : public Arm64Gen::AotImportResolver
{
public:
  int Slot(const void* target) const override;
  void Unresolved(const void* target, const char* what) override;
  // The slot for `value`, named; a value already held keeps its first slot.
  int Add(const std::string& name, const void* value);
  void Set(int slot, const void* value);

  std::vector<std::string> names;
  std::vector<const void*> values;
  std::unordered_map<const void*, int> slot_of;
  u32 unresolved_in_unit = 0;
  std::unordered_map<const void*, std::string> unresolved_seen;
};

// A fact (JitArm64_Aot.cpp, "Facts") is 4 words: kind, a, b, and the answer the block's code was
// compiled for.
enum class Fact : u32
{
  Ram = 1,             // MMU::IsOptimizableRAMAddress(a, b): a constant address is plain RAM
  PairedQuantize = 2,  // JitArm64::AssumesNoPairedQuantize: the block may assume its one GQR is 0
};

struct ImageBlock
{
  u32 ea, feature_flags, nops, nhooks, nfacts, code_off, code_len;
  const u32* ops;    // 2 * nops words: each op's address and instruction
  const u32* hooks;  // 2 * nhooks words: an op's address and its HLE hook index, where it has one
  const u32* facts;  // 4 * nfacts words, in the order the compile asked them
};

// A block of an image made from the disc (JitArm64_AotDisc.cpp, "The records"): its words are the
// code files', so it holds none.
struct DiscBlock
{
  u32 ea, flags;  // a module's: its offset, and ModuleFlags
  u32 code;       // its code's offset
  u32 facts;      // where in disc_facts how many it has is, and then they are

  u64 Key() const { return AotKey(ea, flags); }
};

// A stretch of the executable's code, or of the SDK's low memory code, as the disc holds it
struct FixedCode
{
  u32 address, nwords;
  const u32* words;
  bool Holds(u32 at) const { return at >= address && at - address < 4 * nwords; }
};

// A block's call to a piece of shared code
struct SharedCall
{
  u32 at;     // the call's offset in the block
  u32 piece;  // the index in State::shared
  // for a tail, the word after the call: the guest address the block leaves for, or its offset in
  // the module
  std::optional<u32> destination;
  bool operator==(const SharedCall&) const = default;
};

// A block's branch through X30, that goes straight to the block of `key` where the image has it in
// reach
struct LinkedBranch
{
  u32 at;
  u64 key;
  bool operator==(const LinkedBranch&) const = default;
};

// A block compiled for an image from the disc (JitArm64::AotCompileUnit)
struct Compiled
{
  std::vector<u8> code;
  std::vector<u32> ops, facts;  // each op's address, its offset inside the module being compiled
  bool ends_in_rfi = false;
  std::vector<SharedCall> calls;
  std::vector<LinkedBranch> branches;
  bool operator==(const Compiled&) const = default;
};

// What an emit finds that its own code rules out: said, and no image written
[[noreturn]] void EmitFault(const std::string& what);

// The code of an image made from the disc, and its blocks' records, as they are added
class DiscCode
{
public:
  // `routines`: the shared routines, the image's first bytes; `shared`: State::shared, as it grows
  DiscCode(std::span<const u8> routines, const std::vector<std::vector<u8>>& shared)
      : code(routines.begin(), routines.end()), m_shared(shared)
  {
  }
  void Add(u32 ea, u32 flags, Compiled c);
  // After the last block: all of them laid out, those of `order` first and as it has them, the
  // others as they were added; and each branch that reaches its block made direct
  void Finish(std::span<const u64> order = {});
  bool Has(u64 key) const { return m_index_of.contains(key); }

  size_t added = 0, added_bytes = 0;
  // once finished:
  std::vector<u8> code;
  std::vector<DiscBlock> blocks;  // in their keys' order
  std::vector<u32> facts;         // each distinct list once: how many, then they
  size_t shared_bytes = 0, direct = 0, branches = 0, ordered = 0;

private:
  struct Unplaced
  {
    u32 ea, flags;
    Compiled compiled;
  };
  void Lay(const Unplaced& block);
  void Island();
  void PutWord(size_t at, u32 word);

  const std::vector<std::vector<u8>>& m_shared;
  std::vector<Unplaced> m_unplaced;
  std::unordered_map<u64, size_t> m_index_of;
  std::map<std::vector<u32>, u32> m_facts_at;
  std::unordered_map<u64, u32> m_entry_of;
  // the calls of the blocks since the last island, and every block's branches, by their places here
  std::vector<SharedCall> m_calls;
  std::vector<LinkedBranch> m_branches;
  size_t m_island_at = 0;
};

struct State
{
  Mode mode = Mode::Off;
  Imports imports;
  std::array<std::array<const u8*, 8>, 4> quantized{};
  std::array<const u8*, R_COUNT> routines{};
  FILE* log = nullptr;
  const u8* routines_begin = nullptr;
  size_t routines_size = 0;
  // load, interp
  void* image_handle = nullptr;
  const u8* image_code = nullptr;
  size_t image_code_size = 0;
  // an image made from runs: its blocks by AotKey
  std::unordered_multimap<u64, ImageBlock> image_blocks;
  // one made from the disc: the code files' words, and its blocks by their keys' order, both read
  // where they lie in the image; and the blocks' facts
  std::vector<FixedCode> disc_code;
  std::span<const DiscBlock> disc_blocks;
  std::span<const u32> disc_facts;
  // Links ("Links"): slot k's key, and its stub (link_stubs + LINK_STUB_SIZE * k)
  std::unique_ptr<const u8*[]> link_table;
  std::vector<u64> link_keys;
  std::unordered_map<u64, u32> link_slot_of;
  // the links an image gave before any of this run's (a seeded shape run, an emit from an image)
  size_t seed_links = 0;
  const u8* link_stubs = nullptr;
  // Modules: the image's, their anchors by hash, and, in an emit, the one being compiled, whether
  // the op being compiled took its relocated immediate from the base, and what found no
  // base-relative code
  std::vector<Module> modules;
  std::unordered_map<u64, ModuleAnchor> anchors;
  s32 unit_module = -1;
  u32 unit_base = 0;
  bool half_loaded = false;
  u32 unhandled_in_unit = 0;
  // an image made from the disc, being made or run
  bool from_disc = false;
  // The rest of its making. Whether the block being compiled has its far code after its near code;
  // every address it can leave to, or tells the guest to come back to
  bool far_follows = false;
  std::vector<u32> leaves;
  // its shared code: each distinct piece, and the block's calls to them
  std::vector<std::vector<u8>> shared;
  std::map<std::vector<u8>, u32> shared_of;
  std::vector<SharedCall> shared_calls;
  // its branches to blocks
  std::vector<LinkedBranch> branches;
  // DOLPHIN_AOT_LOG_BLOCKS: how often a window begins and how long it is, in the console's cycles,
  // and when the last one began
  static constexpr u64 FRAME = 729'000'000 / 60;
  u64 block_log_period = 120 * FRAME, block_log_window = 2 * FRAME;
  std::ofstream block_log;
  std::optional<u64> block_log_began;
  bool links_short = false;  // an exit had no slot left in the link table
  // the compile's facts, as it asks them; emit answers from its record's (emit_facts)
  std::vector<u32> facts;
  const std::vector<u32>* emit_facts = nullptr;
  size_t emit_fact = 0;
  bool emit_facts_differ = false;
  struct
  {
    u64 compiled = 0, unresolved_blocks = 0, installs = 0, misses = 0, interp_blocks = 0,
        link_misses = 0, unlinks = 0, fact_refusals = 0, waits = 0,
        module_moves = 0, through_bases = 0;
  } stats;
};

constexpr u64 FNV64_BASIS = 0xcbf29ce484222325ULL;
u64 Fnv64(const void* data, size_t size, u64 h = FNV64_BASIS);
// Writable and executable regions, executable ones, and executable ones no file backs, of this
// process, printed with `label` (macOS; elsewhere a line saying it cannot count).
void VMReport(const char* label);
}  // namespace JitArm64Aot
