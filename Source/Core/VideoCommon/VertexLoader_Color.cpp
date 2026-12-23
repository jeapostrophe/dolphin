// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "VideoCommon/VertexLoader_Color.h"

#include "Common/CommonTypes.h"
#include "Common/EnumMap.h"
#include "Common/MsgHandler.h"

#include "VideoCommon/VertexLoader.h"
#include "VideoCommon/VertexLoaderManager.h"
#include "VideoCommon/VertexLoaderUtils.h"

namespace
{
void Color_Read_Dummy(VertexLoader* loader)
{
  loader->m_colIndex++;
}

void SetCol(VertexLoader* loader, u32 val)
{
  DataWrite(val);
  loader->m_colIndex++;
}

template <typename I, ColorFormat Format>
void Color_ReadIndex(VertexLoader* loader)
{
  const auto index = DataRead<I>();
  const u8* const address =
      VertexLoaderManager::cached_arraybases[CPArray::Color0 + loader->m_colIndex] +
      (index * g_main_cp_state.array_strides[CPArray::Color0 + loader->m_colIndex]);
  SetCol(loader, VertexLoader_Color::Read<Format>(address));
}

template <ColorFormat Format>
void Color_ReadDirect(VertexLoader* loader)
{
  SetCol(loader, VertexLoader_Color::Read<Format>(DataGetPosition()));
  DataSkip(VertexLoader_Color::GetSize(VertexComponentFormat::Direct, Format));
}

using Row = Common::EnumMap<TPipelineFunction, ColorFormat::RGBA8888>;
using Table = Common::EnumMap<Row, VertexComponentFormat::Index16>;

constexpr Table s_table_read_color = {
    Row(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
    Row(Color_ReadDirect<ColorFormat::RGB565>, Color_ReadDirect<ColorFormat::RGB888>,
        Color_ReadDirect<ColorFormat::RGB888x>, Color_ReadDirect<ColorFormat::RGBA4444>,
        Color_ReadDirect<ColorFormat::RGBA6666>, Color_ReadDirect<ColorFormat::RGBA8888>),
    Row(Color_ReadIndex<u8, ColorFormat::RGB565>, Color_ReadIndex<u8, ColorFormat::RGB888>,
        Color_ReadIndex<u8, ColorFormat::RGB888x>, Color_ReadIndex<u8, ColorFormat::RGBA4444>,
        Color_ReadIndex<u8, ColorFormat::RGBA6666>, Color_ReadIndex<u8, ColorFormat::RGBA8888>),
    Row(Color_ReadIndex<u16, ColorFormat::RGB565>, Color_ReadIndex<u16, ColorFormat::RGB888>,
        Color_ReadIndex<u16, ColorFormat::RGB888x>, Color_ReadIndex<u16, ColorFormat::RGBA4444>,
        Color_ReadIndex<u16, ColorFormat::RGBA6666>, Color_ReadIndex<u16, ColorFormat::RGBA8888>),
};

}  // Anonymous namespace

TPipelineFunction VertexLoader_Color::GetFunction(VertexComponentFormat type, ColorFormat format)
{
  if (format > ColorFormat::RGBA8888)
  {
    PanicAlertFmt("Invalid color format {}", format);
    return nullptr;
  }
  return s_table_read_color[type][format];
}

TPipelineFunction VertexLoader_Color::GetDummyFunction()
{
  return Color_Read_Dummy;
}
