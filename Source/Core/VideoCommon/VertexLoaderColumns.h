// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstddef>

#include "Common/CommonTypes.h"
#include "Common/SmallVector.h"
#include "VideoCommon/CPMemory.h"
#include "VideoCommon/VertexLoader.h"

// A vertex loader for where no code may be generated (retro-trainer PLAN RT-140;
// cores/AOT-DESIGN.md, "Vertex loading"). A format fixes the place of each attribute in the vertex
// it is read from and in the one it is written to, so a draw's vertices can be loaded an attribute
// at a time, each in a loop of its own over all of them. Formats are past counting, and the ways to
// load one attribute are few: a type, a number of components and how it is indexed. So all of those
// are compiled here, every format is served, and nothing depends on the game.
//
// Most draws are of a few vertices, where a loop an attribute costs more in starting and ending
// than in loading. So the plainest formats have a loop each that loads whole vertices: floats and
// 32-bit colors, all of them indexed or none, with at most one color and two texture coordinates.
//
// What it writes, and what it leaves for zfreeze, is the software loader's, bit for bit: it is one,
// for the native vertex format, and for a draw with a vertex to skip.
class VertexLoaderColumns final : public VertexLoader
{
public:
  VertexLoaderColumns(const TVtxDesc& vtx_desc, const VAT& vtx_attr);
  int RunVertices(const u8* src, u8* dst, int count) override;

  // A column's loop: over `count` vertices, from `src` to `dst`, each its stride apart; an indexed
  // attribute's array; and what a number that is no float is multiplied by. All in registers: draws
  // are many, and most are of few vertices. False where a vertex is to be skipped.
  using Load = bool (*)(const u8* src, u8* dst, ptrdiff_t src_stride, ptrdiff_t dst_stride,
                        int count, const u8* array, u32 array_stride, float scale);

  // A loop over whole vertices, which knows their sizes and finds the arrays itself
  using LoadWhole = bool (*)(const u8* src, u8* dst, int count);

  // For the tests: that this format has one
  bool IsWhole() const { return m_whole != nullptr; }

private:
  bool LoadColumns(const u8* src, u8* dst, int count) const;

  LoadWhole m_whole = nullptr;

  struct Column
  {
    Load load;
    u32 src_offset, dst_offset;
    u32 array_offset;  // of what it reads in an array's element
    CPArray array;
    float scale;
  };

  // 1 position matrix + 1 position + 3 for the normals + 2 colors + 8 texture coordinates, and for
  // each a texture matrix and what is 0 before it
  Common::SmallVector<Column, 31> m_columns;
};
