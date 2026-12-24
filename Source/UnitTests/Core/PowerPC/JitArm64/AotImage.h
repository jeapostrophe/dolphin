// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Common/CommonTypes.h"
#include "Common/Config/Config.h"
#include "Common/FileUtil.h"
#include "Common/MemoryUtil.h"
#include "Core/ConfigManager.h"
#include "Core/Core.h"
#include "Core/CoreTiming.h"
#include "Core/HW/CPU.h"
#include "Core/HW/Memmap.h"
#include "Core/PowerPC/CachedInterpreter/CachedInterpreter.h"
#include "Core/PowerPC/JitArm64/Jit.h"
#include "Core/PowerPC/JitInterface.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"
#include "UICommon/UICommon.h"

// The emulated machine as far as compiled code needs it, for as long as this lives
class Machine
{
public:
  Machine() : system(Core::System::GetInstance()), m_profile(File::CreateTempDir())
  {
    Core::DeclareAsCPUThread();
    UICommon::SetUserDirectory(m_profile);
    Config::Init();
    SConfig::Init();
    system.GetMemory().Init();
    system.GetPowerPC().Init(PowerPC::CPUCore::Interpreter);
    system.GetCoreTiming().Init();
  }
  ~Machine()
  {
    SetState(CPU::State::PowerDown);
    system.GetJitInterface().Shutdown();
    JitArm64Aot::Configure({});
    system.GetCoreTiming().Shutdown();
    system.GetPowerPC().Shutdown();
    system.GetMemory().Shutdown();
    SConfig::Shutdown();
    Config::Shutdown();
    Core::UndeclareAsCPUThread();
    File::DeleteDirRecursively(m_profile);
  }
  Machine(const Machine&) = delete;
  Machine& operator=(const Machine&) = delete;

  template <typename T>
  T& MakeJit(const JitArm64Aot::Settings& settings)
  {
    JitArm64Aot::Configure(settings);
    auto owned = std::make_unique<T>(system);
    T& jit = *owned;
    system.GetJitInterface().SetJit(std::move(owned));
    jit.Init();
    return jit;
  }

  static void SetState(CPU::State state)
  {
    *const_cast<CPU::State*>(Core::System::GetInstance().GetCPU().GetStatePtr()) = state;
  }

  Core::System& system;

private:
  std::string m_profile;
};

// JitArm64 as it makes an image from the disc and then as it runs one, in one process: the blocks
// are compiled and laid out as an emit's are (JitArm64_AotDisc.cpp), copied to memory that can be
// run, and taken from there as a load takes them. Configured as an emit with no log.
class ImageJit : public JitArm64
{
public:
  using JitArm64::JitArm64;

  static JitArm64Aot::Settings Emit()
  {
    JitArm64Aot::Settings settings;
    settings.mode = JitArm64Aot::Mode::Emit;
    return settings;
  }

  // The modules whose blocks are added after this
  void SetModules(std::vector<JitArm64Aot::Module> modules) { m_aot->modules = std::move(modules); }

  // The blocks at `entries`, addresses in `words`, under the machine's feature flags; or, of
  // `module`, offsets in it, `words` holding it at `base`. Returns how many ops the compiler had no
  // base-relative code for.
  u32 AddBlocks(const std::unordered_map<u32, u32>& words, const std::vector<u32>& entries,
                s32 module = -1, u32 base = 0)
  {
    if (!m_image)
      m_image.emplace(std::span(m_aot->routines_begin, m_aot->routines_size), m_aot->shared);
    m_mmu.SetAotFetchOverride(&words);
    m_aot->unit_module = module;
    m_aot->unit_base = base;
    u32 unhandled = 0;
    const u32 ff = m_ppc_state.feature_flags;
    for (const u32 entry : entries)
    {
      JitArm64Aot::Compiled block;
      if (!AotCompileUnit(base + entry, &block))
        std::abort();
      unhandled += m_aot->unhandled_in_unit + m_aot->imports.unresolved_in_unit;
      m_image->Add(entry, module < 0 ? ff : JitArm64Aot::ModuleFlags(module, ff), block);
    }
    m_aot->unit_module = -1;
    m_mmu.SetAotFetchOverride(nullptr);
    return unhandled;
  }

  // From here this JIT runs the image, whose fixed code is `code` and whose first blocks are
  // those of `order`.
  void StartImage(std::vector<JitArm64Aot::FixedCode> code, const std::vector<u64>& order = {})
  {
    using namespace JitArm64Aot;
    m_image->Finish(order);
    std::array<u32, R_COUNT> entries;
    for (u32 i = 0; i < R_COUNT; i++)
      entries[i] = static_cast<u32>(m_aot->routines[i] - m_aot->routines_begin);
    m_code.AllocCodeSpace(m_image->code.size() + 16);
    {
      const Common::ScopedJITPageWriteAndNoExecute write(m_code.GetRegionPtr());
      memcpy(m_code.GetRegionPtr(), m_image->code.data(), m_image->code.size());
    }
    m_code.FlushIcacheSection(m_code.GetRegionPtr(), m_code.GetRegionPtr() + m_image->code.size());
    blocks.Clear();
    blocks.ClearRangesToFree();
    FreeCodeSpace();
    m_aot->disc_code = std::move(code);
    m_aot->disc_blocks = m_image->blocks;
    m_aot->disc_facts = m_image->facts;
    m_aot->image_code = m_code.GetRegionPtr();
    m_aot->image_code_size = m_image->code.size();
    blocks.SetImageCode(m_aot->image_code, m_aot->image_code + m_aot->image_code_size);
    AotBindRoutines(m_aot->image_code, entries.data());
    m_aot->mode = Mode::Interp;
    AotStartInterpreter();
  }

  void LogBlocks(const std::string& path, u64 period, u64 window)
  {
    m_aot->block_log.open(path);
    m_aot->block_log_period = period;
    m_aot->block_log_window = window;
  }

  // The link table filled but for `left` slots, before any block
  void FillLinks(u32 left)
  {
    constexpr u32 NO_FLAGS = 0x80;  // no block's
    for (u32 i = 0; i < JitArm64Aot::LINKS_MAX - left; i++)
      AotAddLink(JitArm64Aot::AotKey(4 * i, NO_FLAGS));
  }

  void AddAnchor(u32 module, u32 offset)
  {
    const JitArm64Aot::Module& m = m_aot->modules[module];
    m_aot->anchors[JitArm64Aot::AnchorHash(m.words + (offset - m.text) / 4)] = {module, offset};
  }

  // What the image calls for the import `name`, from here on `value`
  void ReplaceImport(const char* name, const void* value)
  {
    const auto& names = m_aot->imports.names;
    const auto it = std::ranges::find(names, name);
    if (it == names.end())
      std::abort();
    m_ppc_state.aot_imports[it - names.begin()] = value;
  }

  void RunInterpreted()
  {
    CachedInterpreter ci(m_system);
    ci.SetJitTiming(this);
    ci.Init();
    blocks.SetShadowCache(ci.GetBlockCache());  // so an icbi reaches its blocks
    ci.Run();
    blocks.SetShadowCache(nullptr);
    ci.Shutdown();
  }

  const JitArm64Aot::State& Aot() const { return *m_aot; }
  const JitArm64Aot::DiscCode& Image() const { return *m_image; }

private:
  struct Code : Arm64Gen::ARM64CodeBlock
  {
    u8* GetRegionPtr() { return region; }
  };
  std::optional<JitArm64Aot::DiscCode> m_image;
  Code m_code;
};
