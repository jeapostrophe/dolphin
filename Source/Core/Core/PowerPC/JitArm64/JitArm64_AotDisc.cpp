// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// JitArm64's AOT image made from the disc (retro-trainer PLAN RT-132; cores/AOT-DESIGN.md, "Finding
// every entry" and "Proof"): every block the JIT could form from the game's own code files, with no
// run behind it. An emit with neither a log nor an earlier image to take its records from.
//
// The code files. The executable (the boot .dol); its modules, the disc's .rso files, relocated as
// JitArm64_AotModules.cpp says, their names of the executable resolved by the disc's .sel file; and
// the code the SDK writes to low memory, taken from the executable's own copy of it (ReadVectors).
// A .rel is not read: the first game that has one brings its reader, and a disc with one is refused
// rather than half covered.
//
// The entries. A block's successors are what the compiler itself says when it compiles it
// (JitArm64::AotLeaves, from every guest address it writes for the guest to run at: exits,
// return addresses, the instruction an exception comes back to), so there is no second copy of the
// block rule or of the exit rules. The roots, for what no exit names: the entry point; every call's
// target and the word after it, wherever the call is; every pointer into the code in the data and
// in the modules' relocations and names; every address code builds from two halves; the vectors.
// Last, the first word of each stretch no block covers yet.
//
// The records, after the image's links and the offset of the code's end (u32 words, little-endian):
//   the fixed code's stretch count, then per stretch: address, word count, words[] (the
//   executable's, then the low memory code by physical address); the module count, then per module:
//   text offset, word count, relocation count, words[] as the file holds them, relocs[4 * n]
//   (ModuleReloc); the anchor count, then per anchor: hash (low, high), module, offset; the
//   blocks' facts' word count, then each distinct list of them: how many, facts[4 * n]
//   (JitArm64_Aot.cpp, "Facts"); the blocks, 4 words each (DiscBlock), in their keys' order.
// So each word of the game's code is there once, and a block names its own by its entry alone: the
// analyzer forms a block from its words and where they end, so where the words it reads in memory
// are the files', the block it forms is the one compiled. A load reads the links, the relocations
// and the anchors, and searches the rest in place.
//
// The form of the blocks, and the code they share: JitArm64_AotForm.cpp. A call to a shared piece
// reaches 128 MB, so an island of the pieces follows each ISLAND_EVERY bytes of blocks, and the
// last blocks, with those the blocks before it call.
//
// The checks. No image is written unless every address in the code that a block links to and every
// word of the code is in a block (padding aside), no block runs off the end of its code file, none
// failed to compile or holds a host address, and each module block is the same machine code, calls
// to shared code, facts and links for two bases. A link to where the game has no code at all is
// named.

#include "Core/PowerPC/JitArm64/JitArm64_Aot.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>

#include "Common/Align.h"
#include "Common/MsgHandler.h"
#include "Common/StringUtil.h"
#include "Common/Swap.h"
#include "Core/CoreTiming.h"
#include "Core/HLE/HLE.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/JitArm64/JitArm64_RegCache.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "DiscIO/DiscUtils.h"
#include "DiscIO/Filesystem.h"
#include "DiscIO/Volume.h"

using namespace Arm64Gen;
using namespace JitArm64Aot;

namespace
{
constexpr u32 NOP = 0x60000000, BLR = 0x4e800020, RFI = 0x4c000064;
constexpr u32 PHYSICAL = 0x3fffffff;

struct Segment
{
  u32 address = 0;
  std::vector<u32> words;
  u32 End() const { return address + 4 * static_cast<u32>(words.size()); }
  bool Holds(u32 at) const { return at % 4 == 0 && at >= address && at < End(); }
};

struct ModuleFile
{
  std::string name;
  u32 text = 0;
  std::vector<u32> words;
  std::vector<ModuleReloc> relocs;
  std::vector<u32> roots;          // offsets in its text
  std::vector<u32> of_executable;  // code addresses it names in the executable
  Module Get() const
  {
    Module m;
    m.text = text;
    m.nwords = static_cast<u32>(words.size());
    m.words = words.data();
    m.relocs = relocs.data();
    m.nrelocs = static_cast<u32>(relocs.size());
    return m;
  }
};

struct GameCode
{
  u32 entry_point = 0;
  std::vector<Segment> text, data;
  u32 bss = 0;
  std::vector<Segment> vectors;  // by physical address
  std::vector<ModuleFile> modules;

  bool IsText(u32 at) const
  {
    return std::ranges::any_of(text, [at](const Segment& s) { return s.Holds(at); });
  }
};

using Bytes = std::vector<u8>;

// The big-endian word at `at`, 0 past the end
u32 Word(const Bytes& file, u64 at)
{
  return at + 4 <= file.size() ? Common::swap32(&file[at]) : 0;
}

std::vector<u32> Words(const Bytes& file, u32 at, u32 size)
{
  std::vector<u32> words(size / 4);
  for (u32 i = 0; i < words.size(); i++)
    words[i] = Word(file, at + 4ULL * i);
  return words;
}

bool ReadDol(const Bytes& file, GameCode* out)
{
  if (file.size() < 0x100)
    return false;
  for (u32 i = 0; i < 18; i++)
  {
    const u32 offset = Word(file, 4 * i), address = Word(file, 0x48 + 4 * i);
    const u32 size = Word(file, 0x90 + 4 * i);
    if (!size)
      continue;
    if (static_cast<u64>(offset) + size > file.size() || address % 4 != 0)
      return false;
    (i < 7 ? out->text : out->data).push_back({address, Words(file, offset, size)});
  }
  out->bss = Word(file, 0xd8);
  out->entry_point = Word(file, 0xe0);
  return out->IsText(out->entry_point);
}

// The SDK's low memory code, from the executable's copy of it. Every exception's vector is one
// template with the exception's number written in its one `li r3, 0`; the system call's is its own.
bool ReadVectors(GameCode* code)
{
  constexpr std::array<u32, 3> TEMPLATE = {0x7c9043a6, 0x808000c0, 0x9064000c};
  constexpr u32 NUMBER = 0x38600000, SYSCALL = 0x7d30faa6;
  constexpr std::array<u32, 15> VECTORS = {0x100, 0x200, 0x300, 0x400, 0x500,  0x600,  0x700, 0x800,
                                           0x900, 0xc00, 0xd00, 0xf00, 0x1300, 0x1400, 0x1700};
  std::vector<u32> exception, syscall;
  for (const Segment& s : code->text)
  {
    for (size_t i = 0; i + 64 <= s.words.size(); i++)
    {
      const auto at = s.words.begin() + i;
      if (exception.empty() && std::equal(TEMPLATE.begin(), TEMPLATE.end(), at))
      {
        // to its second rfi: it leaves by one of two
        const auto first = std::find(at, at + 64, RFI);
        const auto second = first == at + 64 ? first : std::find(first + 1, at + 64, RFI);
        if (second != at + 64)
          exception.assign(at, second + 1);
      }
      if (syscall.empty() && *at == SYSCALL && at[6] == RFI)
        syscall.assign(at, at + 7);
    }
  }
  const auto number = std::ranges::find(exception, NUMBER);
  if (exception.empty() || syscall.empty() || number == exception.end())
    return false;
  for (u32 i = 0; i < VECTORS.size(); i++)
  {
    *number = NUMBER | i;
    code->vectors.push_back({VECTORS[i], VECTORS[i] == 0xc00 ? syscall : exception});
  }
  return true;
}

// An RSO file's header words, as the SDK's RSO.h names them
enum : u32
{
  RSO_SECTIONS = 0x08,
  RSO_SECTION_TABLE = 0x0c,
  RSO_ENTRY_SECTIONS = 0x20,  // a byte each: _prolog's, _epilog's, _unresolved's
  RSO_PROLOG = 0x24,          // and their offsets, a word each
  RSO_INTERNAL = 0x30,        // a table is its offset, then its size
  RSO_EXTERNAL = 0x38,
  RSO_EXPORTS = 0x40,
  RSO_EXPORT_NAMES = 0x48,
  RSO_IMPORTS = 0x4c,
  RSO_IMPORT_NAMES = 0x54,
};

std::string Name(const Bytes& file, u64 at)
{
  std::string name;
  for (; at < file.size() && file[at]; at++)
    name += static_cast<char>(file[at]);
  return name;
}

// A .sel file: the executable's names, each an offset in a section of its link. The file does not
// say where the sections are; the .dol does, by the order the SDK's linker lays them in: .init and
// .text (1, 2), .ctors, .dtors, .rodata, .data (3 to 6), .bss (7), .sdata, .sdata2 (8, 9), .sbss2
// and .sbss (10, 11), the small ones' bss after their data. The exception tables between .init and
// .text have no number.
bool ReadSel(const Bytes& file, const GameCode& code, std::map<std::string, u32>* names)
{
  if (code.text.size() != 2)
    return false;
  std::vector<const Segment*> data;
  for (const Segment& s : code.data)
    if (s.address > code.text[1].address)
      data.push_back(&s);
  if (data.size() != 6)
    return false;
  const std::array<u32, 12> sections = {0,
                                        code.text[0].address,
                                        code.text[1].address,
                                        data[0]->address,
                                        data[1]->address,
                                        data[2]->address,
                                        data[3]->address,
                                        code.bss,
                                        data[4]->address,
                                        data[5]->address,
                                        data[5]->End(),
                                        data[4]->End()};
  const u32 exports = Word(file, RSO_EXPORTS), size = Word(file, RSO_EXPORTS + 4);
  if (static_cast<u64>(exports) + size > file.size())
    return false;
  for (u32 at = exports; at + 16 <= exports + size; at += 16)
  {
    const u32 offset = Word(file, at + 4), section = Word(file, at + 8);
    if (section == 0 || section >= sections.size())
      continue;
    const u32 address = sections[section] + offset;
    // the numbering must put a code name in code, or it is not this executable's
    if (section <= 2 && !code.IsText(address))
      return false;
    names->emplace(Name(file, static_cast<u64>(Word(file, RSO_EXPORT_NAMES)) + Word(file, at)),
                   address);
  }
  return !names->empty();
}

bool ReadRso(const Bytes& file, const GameCode& code, const std::map<std::string, u32>& names,
             ModuleFile* out, std::string* why)
{
  struct Section
  {
    u32 offset, size;
  };
  std::vector<Section> sections;
  const u32 count = Word(file, RSO_SECTIONS), table = Word(file, RSO_SECTION_TABLE);
  if (static_cast<u64>(table) + 8ULL * count > file.size())
  {
    *why = "its section table is past its end";
    return false;
  }
  // The code is the section that holds its _prolog; no flag says so, as a .rel's does
  const u32 text_section = file.size() > RSO_ENTRY_SECTIONS ? file[RSO_ENTRY_SECTIONS] : 0;
  for (u32 i = 0; i < count; i++)
  {
    Section s{Word(file, table + 8 * i), Word(file, table + 8 * i + 4)};
    // Its bss. The file does not say where the game puts it: over the tables a linked module is
    // done with, in Star Successor, the one game measured. Elsewhere each block that names it would
    // be refused where it is met, and interpreted.
    if (s.offset == 0 && s.size)
      s.offset = Common::AlignUp(Word(file, RSO_INTERNAL), 32);
    sections.push_back(s);
  }
  if (text_section == 0 || text_section >= count || sections[text_section].size == 0 ||
      static_cast<u64>(sections[text_section].offset) + sections[text_section].size > file.size())
  {
    *why = "it has no code section";
    return false;
  }
  out->text = sections[text_section].offset;
  out->words = Words(file, out->text, sections[text_section].size);
  const Module module = out->Get();
  const auto root = [&](u32 offset) {
    if (offset % 4 == 0 && module.Holds(offset))
      out->roots.push_back(offset);
  };

  for (const bool external : {false, true})
  {
    const u32 where = external ? RSO_EXTERNAL : RSO_INTERNAL;
    const u32 relocs = Word(file, where), size = Word(file, where + 4);
    const u32 imports = Word(file, RSO_IMPORTS), imports_size = Word(file, RSO_IMPORTS + 4);
    if (static_cast<u64>(relocs) + size > file.size())
    {
      *why = "a relocation table is past its end";
      return false;
    }
    for (u32 at = relocs; at + 12 <= relocs + size; at += 12)
    {
      const u32 offset = Word(file, at), info = Word(file, at + 4), addend = Word(file, at + 8);
      const u32 type = info & 0xff, index = info >> 8;
      ModuleReloc r{offset & ~3u, type, external, addend};
      if (type == 0)
        continue;
      if (external && 12ULL * index + 12 > imports_size)
      {
        *why = "a relocation names an import it lacks";
        return false;
      }
      if (external)
      {
        const std::string name = Name(file, static_cast<u64>(Word(file, RSO_IMPORT_NAMES)) +
                                                Word(file, imports + 12ULL * index));
        const auto it = names.find(name);
        if (it == names.end())
        {
          *why = fmt::format("nothing names its `{}`", name);
          return false;
        }
        r.value += it->second;
      }
      else if (index >= sections.size())
      {
        *why = "a relocation names a section it lacks";
        return false;
      }
      else if (sections[index].offset == 0)  // the absolute section
      {
        r.absolute = 1;
      }
      else
      {
        r.value += sections[index].offset;
      }
      // a pointer, or the low half of an address code builds
      if (type == R_PPC_ADDR32 || type == R_PPC_ADDR16_LO)
      {
        if (!r.absolute)
          root(r.value);
        else if (code.IsText(r.value))
          out->of_executable.push_back(r.value);
      }
      if (module.Holds(r.at))
        out->relocs.push_back(r);
    }
  }
  std::ranges::sort(out->relocs, {}, &ModuleReloc::at);

  const u32 exports = Word(file, RSO_EXPORTS), size = Word(file, RSO_EXPORTS + 4);
  for (u32 at = exports; static_cast<u64>(at) + 16 <= file.size() && at + 16 <= exports + size;
       at += 16)
    if (Word(file, at + 8) == text_section)
      root(out->text + Word(file, at + 4));
  for (u32 i = 0; i < 3; i++)
    if (file[RSO_ENTRY_SECTIONS + i] == text_section)
      root(out->text + Word(file, RSO_PROLOG + 4 * i));
  if (!CheckModule(out->Get()))
  {
    *why = "its relocations are not a module's";
    return false;
  }
  return true;
}

void ListFiles(const DiscIO::FileInfo& directory,
               std::vector<DiscIO::FileInfo::const_iterator>* out)
{
  for (auto it = directory.begin(); it != directory.end(); ++it)
  {
    if (it->IsDirectory())
      ListFiles(*it, out);
    else
      out->push_back(it);
  }
}

bool ReadGameCode(const std::string& path, GameCode* out, std::string* why)
{
  const std::unique_ptr<DiscIO::Volume> volume = DiscIO::CreateVolume(path);
  if (!volume)
  {
    *why = "it is no disc";
    return false;
  }
  const DiscIO::Partition partition = volume->GetGamePartition();
  const auto read = [&](u64 offset, u32 size) {
    Bytes bytes(size);
    if (!volume->Read(offset, size, bytes.data(), partition))
      bytes.clear();
    return bytes;
  };
  const std::optional<u64> dol = DiscIO::GetBootDOLOffset(*volume, partition);
  const std::optional<u32> dol_size =
      dol ? DiscIO::GetBootDOLSize(*volume, partition, *dol) : std::nullopt;
  if (!dol_size || !ReadDol(read(*dol, *dol_size), out))
  {
    *why = "its executable cannot be read";
    return false;
  }
  if (!ReadVectors(out))
  {
    *why = "its executable holds no exception vectors as the SDK's";
    return false;
  }
  const DiscIO::FileSystem* const files = volume->GetFileSystem(partition);
  if (!files)
  {
    *why = "it has no files";
    return false;
  }
  std::vector<DiscIO::FileInfo::const_iterator> all;
  ListFiles(files->GetRoot(), &all);
  std::map<std::string, u32> names;
  std::vector<std::pair<std::string, Bytes>> modules;
  for (const auto& file : all)
  {
    std::string name = file->GetName();
    Common::ToLower(&name);
    if (name.ends_with(".rel"))
    {
      *why = fmt::format("{} is a REL module, which nothing here reads yet", file->GetPath());
      return false;
    }
    if (name.ends_with(".sel") && !ReadSel(read(file->GetOffset(), file->GetSize()), *out, &names))
    {
      *why = fmt::format("{} does not name this executable's sections", file->GetPath());
      return false;
    }
    if (name.ends_with(".rso"))
      modules.emplace_back(file->GetPath(), read(file->GetOffset(), file->GetSize()));
  }
  for (const auto& [name, bytes] : modules)
  {
    std::string reason;
    ModuleFile& m = out->modules.emplace_back();
    m.name = name;
    if (!ReadRso(bytes, *out, names, &m, &reason))
    {
      *why = fmt::format("{}: {}", name, reason);
      return false;
    }
  }
  if (out->modules.size() > PowerPC::PowerPCState::AOT_MODULES)
  {
    *why = "it has more modules than the core places";
    return false;
  }
  return true;
}

// A call's target, for a call to a known address at `at`; none for any other word.
std::optional<u32> CallTarget(UGeckoInstruction inst, u32 at)
{
  if (!inst.LK || (inst.OPCD != 18 && inst.OPCD != 16))
    return std::nullopt;
  const u32 to = inst.OPCD == 18 ? static_cast<u32>(SignExt26(inst.LI << 2)) :
                                   static_cast<u32>(SignExt16(inst.BD << 2));
  return to + (inst.AA ? 0 : at);
}

// Every call's target in a text, and the word after every call: a block there is where the callee
// returns when an exception landed in a callee the JIT inlined.
void AddCalls(u32 address, std::span<const u32> words, std::vector<u32>* roots)
{
  for (u32 i = 0; i < words.size(); i++)
  {
    const UGeckoInstruction inst{words[i]};
    const u32 at = address + 4 * i;
    if (const std::optional<u32> target = CallTarget(inst, at))
      roots->push_back(*target);
    else if (inst.OPCD != 19 || !inst.LK_3 || (inst.SUBOP10 != 16 && inst.SUBOP10 != 528))
      continue;
    roots->push_back(at + 4);
  }
}

// The executable's roots: of these, those in its text are entries.
std::vector<u32> ExecutableRoots(const GameCode& code)
{
  std::vector<u32> roots = {code.entry_point};
  for (const Segment& s : code.data)
    roots.insert(roots.end(), s.words.begin(), s.words.end());
  for (const Segment& s : code.text)
  {
    AddCalls(s.address, s.words, &roots);
    // Addresses built from halves: `lis rX, hi`, then `addi rY, rX, lo` or `ori rX, rX, lo`, by
    // register, along the text to the end of a function
    std::array<std::optional<u32>, 32> high;
    for (const u32 word : s.words)
    {
      const UGeckoInstruction inst{word};
      if (word == BLR)
        high.fill(std::nullopt);
      if (inst.OPCD == 15 && inst.RA == 0)
      {
        high[inst.RD] = inst.UIMM << 16;
        continue;
      }
      if (inst.OPCD == 14 && high[inst.RA])
        roots.push_back(*high[inst.RA] + static_cast<u32>(s32{inst.SIMM_16}));
      else if (inst.OPCD == 24 && high[inst.RA])
        roots.push_back(*high[inst.RA] | inst.UIMM);
      // what writes rD: an add, or a load
      if (inst.OPCD == 14 || inst.OPCD == 15 || (inst.OPCD >= 32 && inst.OPCD <= 35) ||
          (inst.OPCD >= 40 && inst.OPCD <= 43))
        high[inst.RD].reset();
    }
  }
  for (const ModuleFile& m : code.modules)
    roots.insert(roots.end(), m.of_executable.begin(), m.of_executable.end());
  return roots;
}

bool IsPadding(u32 word)
{
  return word == 0 || word == NOP || word == BLR;
}

// The emit keeps one anchor in each this many words that have one
constexpr u32 ANCHOR_STRIDE = 64;

// How far a B or a BL goes, and how much code is between two islands: less, by room for the pieces
// of one
constexpr s64 BRANCH_REACH = 1 << 27;
constexpr size_t ISLAND_EVERY = 96 << 20;

// Each module's anchors: the first run in each ANCHOR_STRIDE words that no relocation touches and
// that occurs once in the modules and `fixed` together. As the meta holds them.
std::vector<u32> MakeAnchors(const std::vector<Module>& modules, const std::vector<Segment>& fixed)
{
  std::unordered_map<u64, u32> times;
  const auto runs = [](size_t nwords) {
    return nwords < ANCHOR_WORDS ? 0 : nwords - ANCHOR_WORDS + 1;
  };
  for (const Module& m : modules)
    for (size_t i = 0; i < runs(m.nwords); i++)
      times[AnchorHash(m.words + i)]++;
  for (const Segment& s : fixed)
    for (size_t i = 0; i < runs(s.words.size()); i++)
      times[AnchorHash(&s.words[i])]++;
  std::vector<u32> out{0};
  for (u32 n = 0; n < modules.size(); n++)
  {
    const Module& m = modules[n];
    size_t next = 0;
    for (size_t i = 0; i < runs(m.nwords); i++)
    {
      const u32 offset = m.text + 4 * static_cast<u32>(i);
      if (i < next)
        continue;
      const u64 hash = AnchorHash(m.words + i);
      bool plain = times[hash] == 1;
      for (u32 k = 0; k < ANCHOR_WORDS && plain; k++)
        plain = !m.RelocAt(offset + 4 * k);
      if (!plain)
        continue;
      out.insert(out.end(), {static_cast<u32>(hash), static_cast<u32>(hash >> 32), n, offset});
      out[0]++;
      next = (i / ANCHOR_STRIDE + 1) * ANCHOR_STRIDE;
    }
  }
  return out;
}
}  // namespace

void DiscCode::PutWord(size_t at, u32 word)
{
  memcpy(&code[at], &word, 4);
}

void DiscCode::Add(u32 ea, u32 flags, Compiled c)
{
  // One block a key is what lets a branch be direct
  if (!m_index_of.emplace(AotKey(ea, flags), m_unplaced.size()).second)
    EmitFault(fmt::format("two blocks of the key {:x}", AotKey(ea, flags)));
  added++;
  added_bytes += c.code.size();
  m_unplaced.push_back({ea, flags, std::move(c)});
}

void DiscCode::Lay(const Unplaced& b)
{
  const Compiled& c = b.compiled;
  const u32 at = static_cast<u32>(code.size());
  for (SharedCall call : c.calls)
  {
    call.at += at;
    m_calls.push_back(call);
  }
  for (LinkedBranch branch : c.branches)
  {
    branch.at += at;
    m_branches.push_back(branch);
  }
  const auto [it, fresh] = m_facts_at.emplace(c.facts, static_cast<u32>(facts.size()));
  if (fresh)
  {
    facts.push_back(static_cast<u32>(c.facts.size() / 4));
    facts.insert(facts.end(), c.facts.begin(), c.facts.end());
  }
  blocks.push_back({b.ea, b.flags, at, it->second});
  m_entry_of.emplace(blocks.back().Key(), at);
  code.insert(code.end(), c.code.begin(), c.code.end());
  if (code.size() - m_island_at > ISLAND_EVERY)
    Island();
}

void DiscCode::Island()
{
  std::map<u32, size_t> placed;
  for (const SharedCall& call : m_calls)
  {
    const auto [it, fresh] = placed.emplace(call.piece, code.size());
    if (fresh)
    {
      const std::vector<u8>& piece = m_shared[call.piece];
      code.insert(code.end(), piece.begin(), piece.end());
      shared_bytes += piece.size();
    }
    const s64 distance = static_cast<s64>(it->second) - call.at;
    if (distance <= 0 || distance >= BRANCH_REACH)
      EmitFault("a call out of its shared code's reach");
    PutWord(call.at, 0x94000000 | static_cast<u32>(distance >> 2));  // BL
    if (call.destination)
      PutWord(call.at + 4, *call.destination);
  }
  m_calls.clear();
  m_island_at = code.size();
}

void DiscCode::Finish(std::span<const u64> order)
{
  std::vector<bool> placed(m_unplaced.size());
  for (const u64 key : order)
  {
    const auto it = m_index_of.find(key);
    if (it == m_index_of.end() || placed[it->second])
      continue;
    placed[it->second] = true;
    ordered++;
    Lay(m_unplaced[it->second]);
  }
  for (size_t i = 0; i < m_unplaced.size(); i++)
  {
    if (!placed[i])
      Lay(m_unplaced[i]);
  }
  m_unplaced = {};
  Island();
  branches = m_branches.size();
  for (const LinkedBranch& branch : m_branches)
  {
    const auto it = m_entry_of.find(branch.key);
    if (it == m_entry_of.end())
      continue;
    const s64 distance = static_cast<s64>(it->second) - branch.at;
    if (distance >= BRANCH_REACH || distance < -BRANCH_REACH)
      continue;
    u32 word;
    memcpy(&word, &code[branch.at], 4);
    constexpr u32 BR_X30 = 0xd61f03c0, BLR_X30 = 0xd63f03c0;
    if (word != BR_X30 && word != BLR_X30)
      EmitFault(fmt::format("no branch at {:x}", branch.at));
    PutWord(branch.at, (word == BLR_X30 ? 0x94000000 : 0x14000000) |
                           (static_cast<u32>(distance >> 2) & 0x3ffffff));  // BL, B
    direct++;
  }
  std::ranges::sort(blocks, {}, &DiscBlock::Key);
}

// The order. A frame runs some thousands of the hundreds of thousands of blocks, most of them a few
// times, and what it waits for is their code to come into the caches. So the blocks that recorded
// play ran are laid together, in the order they ran in (retro-trainer keeps the lists with its
// tools: its cores/README.md, "The order of an image's blocks"). A list says where a block lies and
// nothing else: a block it does not name comes after, and a name of no block is passed over.
//
// A run with an image writes such a list. Every block_log_period, at the next block to be
// installed, all are taken out; those installed again within block_log_window are the ones it runs.
void JitArm64::AotLogBlock(u64 key)
{
  const u64 now = m_system.GetCoreTiming().GetTicks();
  // (a state that is loaded may take the time back)
  if (!m_aot->block_log_began || now - *m_aot->block_log_began >= m_aot->block_log_period)
  {
    m_aot->block_log_began = now;
    blocks.Clear();
    m_aot->block_log << "-\n";
  }
  if (now - *m_aot->block_log_began < m_aot->block_log_window)
    m_aot->block_log << fmt::format("{:x}\n", key) << std::flush;
}

bool JitArm64::AotCompileUnit(u32 ea, Compiled* out)
{
  m_aot_last_block = nullptr;
  Jit(ea, false);
  const JitBlock* const b = m_aot_last_block;
  if (!b)
    return false;
  out->code.assign(b->normalEntry, b->near_end);
  out->facts = m_aot->facts;
  out->calls = m_aot->shared_calls;
  out->branches = m_aot->branches;
  out->ops.clear();
  for (u32 i = 0; i < code_block.m_num_instructions; i++)
  {
    const u32 address = m_code_buffer[i].address;
    out->ops.push_back(AotUnitOffset(address).value_or(address));
    out->ends_in_rfi = m_code_buffer[i].inst.hex == RFI;
  }
  EraseSingleBlock(*b);
  return true;
}

void JitArm64::AotEmitDisc()
{
  const Settings& cfg = GetSettings();
  const auto start = std::chrono::steady_clock::now();
  // An assertion of the compiler's is a log line where the core runs, and the code goes on wrong
  Common::SetEnableAlert(true);
  Common::RegisterMsgAlertHandler(
      [](const char*, const char* text, bool, Common::MsgType) -> bool { EmitFault(text); });
  GameCode game;
  if (std::string why; !ReadGameCode(cfg.disc, &game, &why))
  {
    fprintf(stderr, "JitArm64 AOT emit: no image from %s: %s\n", cfg.disc.c_str(), why.c_str());
    std::exit(2);
  }
  for (const ModuleFile& m : game.modules)
    m_aot->modules.push_back(m.Get());

  std::vector<u64> order;
  if (std::ifstream file; !cfg.order.empty())
  {
    file.open(cfg.order);
    for (u64 key; file >> std::hex >> key;)
      order.push_back(key);
    if (order.empty() || !file.eof())
      EmitFault("no list of blocks in " + cfg.order);
  }

  DiscCode image({m_aot->routines_begin, m_aot->routines_size}, m_aot->shared);
  u32 failed = 0, unresolved = 0, unhandled = 0, differs = 0, holes = 0;
  const auto compile = [&](u32 ea, Compiled* out) {
    if (!AotCompileUnit(ea, out))
    {
      fprintf(stderr, "JitArm64 AOT emit: %08x did not compile\n", ea);
      failed++;
      return false;
    }
    unresolved += m_aot->imports.unresolved_in_unit != 0;
    unhandled += m_aot->unhandled_in_unit != 0;
    return true;
  };

  // Compiles from `roots` until no block leads to another of `text` (as `block_at` compiles them,
  // giving what each leads to), then from the first word of each stretch left uncovered.
  struct Text
  {
    u32 address;
    std::span<const u32> words;
  };
  const auto close = [&](const std::vector<Text>& text, std::vector<u32> todo,
                         const auto& block_at) {
    std::vector<std::vector<bool>> covered;
    std::unordered_set<u32> seen;
    for (const Text& t : text)
      covered.emplace_back(t.words.size());
    const auto place = [&](u32 at) -> std::optional<std::pair<size_t, u32>> {
      for (size_t i = 0; i < text.size(); i++)
        if (at % 4 == 0 && at >= text[i].address &&
            (at - text[i].address) / 4 < text[i].words.size())
          return std::pair(i, (at - text[i].address) / 4);
      return std::nullopt;
    };
    const auto run = [&] {
      while (!todo.empty())
      {
        const u32 at = todo.back();
        todo.pop_back();
        if (!place(at) || !seen.insert(at).second)
          continue;
        const Compiled* const c = block_at(at, &todo);
        for (size_t i = 0; c && i < c->ops.size(); i++)
          if (const auto w = place(c->ops[i]))
            covered[w->first][w->second] = true;
      }
    };
    run();
    u32 gaps = 0, padding = 0;
    for (size_t t = 0; t < text.size(); t++)
    {
      for (u32 i = 0; i < text[t].words.size(); i++)
      {
        if (covered[t][i])
          continue;
        if (IsPadding(text[t].words[i]))
        {
          padding++;
          continue;
        }
        gaps++;
        todo.push_back(text[t].address + 4 * i);
        run();
        holes += !covered[t][i];
      }
    }
    return std::pair(gaps, padding);
  };

  const u32 saved_ff = m_ppc_state.feature_flags;
  const std::unordered_map<u32, u32> no_hooks;
  HLE::SetAotHookOverride(&no_hooks);
  constexpr u32 VIRTUAL = FEATURE_FLAG_MSR_DR | FEATURE_FLAG_MSR_IR;
  std::unordered_map<u32, u32> fixed_words, low_words;
  u32 top = 0;
  for (const Segment& s : game.text)
  {
    top = std::max(top, s.End());
    for (u32 i = 0; i < s.words.size(); i++)
    {
      fixed_words.emplace(s.address + 4 * i, s.words[i]);
      low_words.emplace((s.address + 4 * i) & PHYSICAL, s.words[i]);
    }
  }
  for (const Segment& s : game.vectors)
    for (u32 i = 0; i < s.words.size(); i++)
      low_words[s.address + 4 * i] = s.words[i];

  // The modules first: what they call in the executable are its roots. Two bases above the
  // executable whose sums with an offset always differ in the high half and, for most offsets, in
  // the low half's sign.
  std::vector<u32> roots = ExecutableRoots(game);
  m_ppc_state.feature_flags = static_cast<CPUEmuFeatureFlags>(VIRTUAL);
  const std::array<u32, 2> bases = {(top & 0xffff0000) + 0x001147a0,
                                    (top & 0xffff0000) + 0x0095bc60};
  std::array<std::unordered_map<u32, u32>, 2> words;
  if (!game.modules.empty())
    words.fill(fixed_words);
  Compiled block, other;
  for (u32 n = 0; n < game.modules.size(); n++)
  {
    const Module& m = m_aot->modules[n];
    // A wrapped branch would go to the same wrong target from both bases, which no comparison sees
    if (!m.BranchesReach(bases[0]) || !m.BranchesReach(bases[1]))
    {
      fprintf(stderr, "JitArm64 AOT emit: %s: a branch does not reach from %08x or %08x\n",
              game.modules[n].name.c_str(), bases[0], bases[1]);
      failed++;
      continue;
    }
    const u32 differs_before = differs;
    const size_t blocks_before = image.added, code_before = image.added_bytes;
    std::vector<u32> linked;
    for (u32 offset = m.text; m.Holds(offset); offset += 4)
    {
      linked.push_back(m.WordAt(offset, bases[0]));
      for (u32 b = 0; b < 2; b++)
        words[b][bases[b] + offset] = m.WordAt(offset, bases[b]);
    }
    std::vector<u32> calls, todo = game.modules[n].roots;
    AddCalls(bases[0] + m.text, linked, &calls);
    const auto lead_to = [&](u32 at, std::vector<u32>* out) {
      if (m.Holds(at - bases[0]))
        out->push_back(at - bases[0]);
      else
        roots.push_back(at);
    };
    for (const u32 at : calls)
      lead_to(at, &todo);
    m_aot->unit_module = static_cast<s32>(n);
    const auto block_at = [&](u32 offset, std::vector<u32>* next) -> const Compiled* {
      for (u32 b = 2; b-- > 0;)  // the first base last: what the block leads to is that one's
      {
        m_aot->unit_base = bases[b];
        m_mmu.SetAotFetchOverride(&words[b]);
        if (!compile(bases[b] + offset, b ? &other : &block))
          return nullptr;
      }
      for (const u32 at : m_aot->leaves)
        lead_to(at, next);
      if (!(block == other) && differs++ < 10)
      {
        const size_t shorter = std::min(block.code.size(), other.code.size());
        size_t at = 0;
        while (at + 4 <= shorter && !memcmp(&block.code[at], &other.code[at], 4))
          at += 4;
        fprintf(stderr,
                "JitArm64 AOT emit: module %u, offset %x: not the same for two bases (%s, +%zx)\n",
                n, offset,
                block.code != other.code         ? "code" :
                block.calls != other.calls       ? "shared code" :
                block.branches != other.branches ? "links" :
                                                   "ops or facts",
                at);
      }
      image.Add(offset, ModuleFlags(n, VIRTUAL), block);
      return &block;
    };
    const auto [gaps, padding] =
        close(std::vector<Text>{{m.text, std::span(m.words, m.nwords)}}, todo, block_at);
    m_aot->unit_module = -1;
    for (u32 b = 0; b < 2; b++)
      for (u32 offset = m.text; m.Holds(offset); offset += 4)
        words[b].erase(bases[b] + offset);
    fprintf(
        stderr,
        "JitArm64 AOT emit: module %u, %s: %zu blocks, %zu bytes of code, %u from a gap, %u words "
        "of padding in none; %u not the same for two bases\n",
        n, game.modules[n].name.c_str(), image.added - blocks_before,
        image.added_bytes - code_before, gaps, padding, differs - differs_before);
  }

  // The executable; then, with translation off, the vectors and whatever of it returns by an rfi
  // (the SDK runs such functions at their physical addresses)
  std::vector<u32> low_roots;
  for (const bool low : {false, true})
  {
    const u32 flags = low ? 0 : VIRTUAL;
    m_ppc_state.feature_flags = static_cast<CPUEmuFeatureFlags>(flags);
    m_mmu.SetAotFetchOverride(low ? &low_words : &fixed_words);
    const auto block_at = [&](u32 at, std::vector<u32>* next) -> const Compiled* {
      if (!compile(at, &block))
        return nullptr;
      next->insert(next->end(), m_aot->leaves.begin(), m_aot->leaves.end());
      if (!low && block.ends_in_rfi)
        low_roots.push_back(at & PHYSICAL);
      image.Add(at, flags, block);
      return &block;
    };
    const size_t blocks_before = image.added;
    if (!low)
    {
      std::vector<Text> text;
      for (const Segment& s : game.text)
        text.push_back({s.address, s.words});
      const auto [gaps, padding] = close(text, roots, block_at);
      fprintf(
          stderr,
          "JitArm64 AOT emit: the executable: %zu blocks, %u from a gap, %u words of padding in "
          "none\n",
          image.added - blocks_before, gaps, padding);
      continue;
    }
    // no gaps to fill here: the executable's words are covered above
    std::unordered_set<u32> seen;
    for (const Segment& s : game.vectors)
      low_roots.push_back(s.address);
    while (!low_roots.empty())
    {
      const u32 at = low_roots.back();
      low_roots.pop_back();
      if (low_words.contains(at) && seen.insert(at).second)
        block_at(at, &low_roots);
    }
    fprintf(stderr, "JitArm64 AOT emit: with translation off: %zu blocks\n",
            image.added - blocks_before);
  }
  m_mmu.SetAotFetchOverride(nullptr);
  HLE::SetAotHookOverride(nullptr);
  m_ppc_state.feature_flags = static_cast<CPUEmuFeatureFlags>(saved_ff);

  image.Finish(order);
  if (!cfg.order.empty())
  {
    fprintf(stderr, "JitArm64 AOT emit: %zu blocks laid first, of the %zu %s names\n",
            image.ordered, order.size(), cfg.order.c_str());
  }

  // Closed: every link's target is a block, but for what is no code of the game's
  u32 nowhere = 0;
  for (const u64 key : m_aot->link_keys)
  {
    if (image.Has(key))
      continue;
    const u32 at = static_cast<u32>(key), flags = static_cast<u32>(key >> 32);
    const s32 module = ModuleOf(flags);
    // The word after a code file's last, too: a block that runs off the end goes on, in memory,
    // into whatever is there, so it is never the block compiled
    const auto code_or_end = [&](u32 where) {
      return module >= 0 ? m_aot->modules[module].Holds(where) :
             flags       ? game.IsText(where) :
                           low_words.contains(where);
    };
    const bool in_code = code_or_end(at) || code_or_end(at - 4);
    if ((in_code ? holes : nowhere)++ < 20)
      fprintf(stderr, "JitArm64 AOT emit: a block leaves for %x (flags %x), %s\n", at, flags,
              in_code ? "in its code, which has none: a hole" : "where the game has no code");
  }

  std::vector<u32> records;
  const auto put = [&records](std::span<const u32> w) {
    records.insert(records.end(), w.begin(), w.end());
  };
  records.push_back(static_cast<u32>(game.text.size() + game.vectors.size()));
  for (const auto* const stretches : {&game.text, &game.vectors})
  {
    for (const Segment& s : *stretches)
    {
      records.insert(records.end(), {s.address, static_cast<u32>(s.words.size())});
      put(s.words);
    }
  }
  records.push_back(static_cast<u32>(m_aot->modules.size()));
  for (const Module& m : m_aot->modules)
  {
    records.insert(records.end(), {m.text, m.nwords, m.nrelocs});
    put({m.words, m.nwords});
    put({reinterpret_cast<const u32*>(m.relocs), 4 * static_cast<size_t>(m.nrelocs)});
  }
  put(MakeAnchors(m_aot->modules, game.text));
  records.push_back(static_cast<u32>(image.facts.size()));
  put(image.facts);
  put({reinterpret_cast<const u32*>(image.blocks.data()), 4 * image.blocks.size()});
  if (m_aot->links_short)
  {
    fprintf(stderr,
            "JitArm64 AOT emit: no image: the game's blocks leave for more places than the link "
            "table's %u slots (LINKS_GROUPS)\n",
            LINKS_MAX);
  }
  const std::vector<u8> meta =
      AotImageMeta(&image.code, DISC_IMAGE_VERSION, static_cast<u32>(image.blocks.size()), records);
  const bool bad = failed || unresolved || unhandled || differs || holes || m_aot->links_short;
  fprintf(
      stderr,
      "JitArm64 AOT emit: from the disc: %zu blocks, %zu bytes of code, %zu links (%u to no code "
      "of "
      "the game's); %u holes, %u failed, %u with a host address, %u with "
      "no base-relative code, %u "
      "not the same for two bases; %.1f s\n",
      image.blocks.size(), image.code.size(), m_aot->link_keys.size(), nowhere, holes, failed,
      unresolved, unhandled, differs,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  fprintf(
      stderr,
      "JitArm64 AOT emit: %zu distinct pieces of shared code, %zu bytes in the image; %zu of %zu "
      "branches to a block go straight there\n",
      m_aot->shared.size(), image.shared_bytes, image.direct, image.branches);
  if (!bad)
    AotWriteImage(image.code, meta);
  fflush(stderr);
  std::_Exit(bad ? 3 : 0);
}

// The records of an image made from the disc, from the word after its stubs' offset. What a load
// would have to read a whole table to check (a block's offsets) is checked where the block is
// installed.
bool JitArm64::AotReadDiscRecords(const u32* w, const u32* end, u32 nblocks, std::string* why)
{
  State& aot = *m_aot;
  aot.disc_code.clear();
  aot.modules.clear();
  aot.anchors.clear();
  const auto have = [&](u64 n) { return static_cast<u64>(end - w) >= n; };
  const auto ends_in = [&](const char* what) {
    *why = fmt::format("the meta ends inside {}", what);
    return false;
  };
  for (u32 n = have(1) ? *w++ : 0; n; n--)
  {
    if (!have(2) || !have(2 + static_cast<u64>(w[1])))
      return ends_in("the fixed code");
    aot.disc_code.push_back({w[0], w[1], w + 2});
    w += 2 + static_cast<size_t>(w[1]);
  }
  const u32 count = have(1) ? *w++ : 0;
  if (count > PowerPC::PowerPCState::AOT_MODULES)
  {
    *why = fmt::format("{} modules, more than the core places", count);
    return false;
  }
  for (u32 i = 0; i < count; i++)
  {
    if (!have(3) || !have(3 + static_cast<u64>(w[1]) + 4ULL * w[2]))
      return ends_in("a module");
    Module m;
    m.text = w[0];
    m.nwords = w[1];
    m.nrelocs = w[2];
    m.words = w + 3;
    m.relocs = reinterpret_cast<const ModuleReloc*>(m.words + m.nwords);
    w = m.words + m.nwords + 4 * static_cast<size_t>(m.nrelocs);
    if (!CheckModule(m))
    {
      *why = fmt::format("module {} is malformed", i);
      return false;
    }
    aot.modules.push_back(m);
  }
  if (!have(1) || !have(1 + 4ULL * w[0]))
    return ends_in("the anchors");
  for (u32 n = *w++; n; n--, w += 4)
  {
    if (w[2] >= count)
    {
      *why = fmt::format("an anchor names module {}", w[2]);
      return false;
    }
    aot.anchors.emplace(static_cast<u64>(w[1]) << 32 | w[0], ModuleAnchor{w[2], w[3]});
  }
  if (!have(1) || !have(1 + static_cast<u64>(w[0])))
    return ends_in("the facts");
  aot.disc_facts = {w + 1, w[0]};
  w += 1 + aot.disc_facts.size();
  static_assert(sizeof(DiscBlock) == 16);
  if (static_cast<u64>(end - w) != 4ULL * nblocks || nblocks == 0)
    return ends_in("the blocks, or after them");
  aot.disc_blocks = {reinterpret_cast<const DiscBlock*>(w), nblocks};
  const auto known = [count](u64 key) {
    return ModuleOf(static_cast<u32>(key >> 32)) < static_cast<s32>(count);
  };
  // the last block's key is the greatest, so its module is
  if (!known(aot.disc_blocks.back().Key()) || !std::ranges::all_of(aot.link_keys, known))
  {
    *why = "a block or a link names a module it lacks";
    return false;
  }
  return true;
}

std::optional<u32> JitArm64::AotFileWord(u32 address, s32 module, u32 base) const
{
  if (module >= 0)
  {
    const Module& m = m_aot->modules[module];
    if (m.Holds(address - base))
      return m.WordAt(address - base, base);
  }
  for (const FixedCode& c : m_aot->disc_code)
    if (c.Holds(address))
      return c.words[(address - c.address) / 4];
  // with translation off, the executable's by its physical address
  if (address <= PHYSICAL && !(m_ppc_state.feature_flags & FEATURE_FLAG_MSR_IR))
    for (const FixedCode& c : m_aot->disc_code)
      if (c.address > PHYSICAL && c.Holds(address | 0x80000000))
        return c.words[((address | 0x80000000) - c.address) / 4];
  return std::nullopt;
}
