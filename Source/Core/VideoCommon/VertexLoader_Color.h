// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstring>

#include "Common/CommonTypes.h"
#include "Common/EnumMap.h"
#include "Common/Inline.h"
#include "Common/Swap.h"

#include "VideoCommon/CPMemory.h"
#include "VideoCommon/VertexLoader.h"

class VertexLoader_Color
{
public:
  static DOLPHIN_FORCE_INLINE u32 GetSize(VertexComponentFormat type, ColorFormat format)
  {
    if (format > ColorFormat::RGBA8888)
    {
      PanicAlertFmt("Invalid color format {}", format);
      return 0;
    }
    return s_table_size[type][format];
  }

  // The color at `at`, as AABBGGRR
  template <ColorFormat Format>
  static DOLPHIN_FORCE_INLINE u32 Read(const u8* at)
  {
    constexpr u32 ALPHA = 0xFF000000;
    if constexpr (Format == ColorFormat::RGB565)
    {
      // RRRRRGGG GGGBBBBB
      const u32 val = Common::swap16(at);
      u32 col = (val >> 8) & 0x0000F8;
      col |= (val << 5) & 0x00FC00;
      col |= (val << 19) & 0xF80000;
      col |= (col >> 5) & 0x070007;
      col |= (col >> 6) & 0x000300;
      return col | ALPHA;
    }
    else if constexpr (Format == ColorFormat::RGBA4444)
    {
      // Read as it lies, BARG
      u16 val;
      std::memcpy(&val, at, sizeof(u16));
      u32 col = val & 0x00F0;       // col  = 000000R0;
      col |= (val & 0x000F) << 12;  // col |= 0000G000;
      col |= (val & 0xF000) << 8;   // col |= 00B00000;
      col |= (val & 0x0F00) << 20;  // col |= A0000000;
      return col | col >> 4;        // A0B0G0R0 | 0A0B0G0R;
    }
    else if constexpr (Format == ColorFormat::RGBA6666)
    {
      // RRRRRRGG GGGGBBBB BBAAAAAA
      const u32 val = Common::swap24(at);
      u32 col = (val >> 16) & 0x000000FC;
      col |= (val >> 2) & 0x0000FC00;
      col |= (val << 12) & 0x00FC0000;
      col |= (val << 26) & 0xFC000000;
      return col | ((col >> 6) & 0x03030303);
    }
    else
    {
      // (RGB888 reads a byte past it, as the others' loaders do)
      u32 col;
      std::memcpy(&col, at, sizeof(u32));
      return Format == ColorFormat::RGBA8888 ? col : col | ALPHA;
    }
  }

  static TPipelineFunction GetFunction(VertexComponentFormat type, ColorFormat format);

  // It is important to synchronize colIndex, or else the wrong color array will be used
  static TPipelineFunction GetDummyFunction();

private:
  template <typename T, auto last_member>
  using EnumMap = typename Common::EnumMap<T, last_member>;

  using SizeTable = EnumMap<EnumMap<u32, ColorFormat::RGBA8888>, VertexComponentFormat::Index16>;

  static constexpr SizeTable s_table_size = []() consteval {
    SizeTable table{};

    using VCF = VertexComponentFormat;

    table[VCF::Direct] = {2u, 3u, 4u, 2u, 3u, 4u};
    table[VCF::Index8] = {1u, 1u, 1u, 1u, 1u, 1u};
    table[VCF::Index16] = {2u, 2u, 2u, 2u, 2u, 2u};

    return table;
  }();
};
