// Copyright 2026 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "VideoCommon/VertexLoaderColumns.h"

#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cstring>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>

#include "Common/Assert.h"
#include "Common/CommonTypes.h"
#include "Common/Inline.h"
#include "Common/Swap.h"

#include "VideoCommon/VertexLoaderManager.h"
#include "VideoCommon/VertexLoader_Color.h"
#include "VideoCommon/VertexLoader_Normal.h"
#include "VideoCommon/VertexLoader_Position.h"
#include "VideoCommon/VertexLoader_TextCoord.h"

namespace
{
using Load = VertexLoaderColumns::Load;

struct Direct
{
};

template <typename T>
DOLPHIN_FORCE_INLINE T Read(const u8* at)
{
  T value;
  std::memcpy(&value, at, sizeof(T));
  return value;
}

template <typename T>
DOLPHIN_FORCE_INLINE void Write(u8* at, T value)
{
  std::memcpy(at, &value, sizeof(T));
}

// `each(from, to)` for each vertex. `Skips`: an index of all ones is a vertex that is not there.
template <typename Index, bool Skips, typename Each>
DOLPHIN_FORCE_INLINE bool ForEach(const u8* src, u8* dst, ptrdiff_t src_stride,
                                  ptrdiff_t dst_stride, int count, const u8* array,
                                  u32 array_stride, Each each)
{
  // (not unrolled: most draws are over before that pays)
#pragma clang loop unroll(disable)
  for (; count != 0; count--)
  {
    if constexpr (std::is_same_v<Index, Direct>)
    {
      each(src, dst);
    }
    else
    {
      const Index index = Common::FromBigEndian(Read<Index>(src));
      if (Skips && index == std::numeric_limits<Index>::max()) [[unlikely]]
        return false;
      each(array + index * array_stride, dst);
    }
    src += src_stride;
    dst += dst_stride;
  }
  return true;
}

// N components of type T, each read and written alone: no byte past them is touched
template <typename T, int N>
DOLPHIN_FORCE_INLINE void LoadFloats(const u8* from, u8* to, float32x4_t scale)
{
  uint8x16_t out;
  if constexpr (std::is_same_v<T, float>)
  {
    if constexpr (N == 1)
      out = vreinterpretq_u8_u32(
          vld1q_lane_u32(reinterpret_cast<const u32*>(from), vdupq_n_u32(0), 0));
    else
      out = vcombine_u8(vld1_u8(from), vdup_n_u8(0));
    if constexpr (N == 3)
    {
      out = vreinterpretq_u8_u32(
          vld1q_lane_u32(reinterpret_cast<const u32*>(from + 8), vreinterpretq_u32_u8(out), 2));
    }
    out = vrev32q_u8(out);
  }
  else
  {
    int32x4_t wide;
    if constexpr (sizeof(T) == 2)
    {
      uint8x8_t in;
      if constexpr (N == 1)
        in = vreinterpret_u8_u16(
            vld1_lane_u16(reinterpret_cast<const u16*>(from), vdup_n_u16(0), 0));
      else
        in = vreinterpret_u8_u32(
            vld1_lane_u32(reinterpret_cast<const u32*>(from), vdup_n_u32(0), 0));
      if constexpr (N == 3)
      {
        in = vreinterpret_u8_u16(
            vld1_lane_u16(reinterpret_cast<const u16*>(from + 4), vreinterpret_u16_u8(in), 2));
      }
      in = vrev16_u8(in);
      if constexpr (std::is_signed_v<T>)
        wide = vmovl_s16(vreinterpret_s16_u8(in));
      else
        wide = vreinterpretq_s32_u32(vmovl_u16(vreinterpret_u16_u8(in)));
    }
    else
    {
      uint8x8_t in = vdup_n_u8(0);
      if constexpr (N == 1)
        in = vld1_lane_u8(from, in, 0);
      else
        in = vreinterpret_u8_u16(
            vld1_lane_u16(reinterpret_cast<const u16*>(from), vdup_n_u16(0), 0));
      if constexpr (N == 3)
        in = vld1_lane_u8(from + 2, in, 2);
      if constexpr (std::is_signed_v<T>)
        wide = vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_u8(in))));
      else
        wide = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(in))));
    }
    out = vreinterpretq_u8_f32(vmulq_f32(vcvtq_f32_s32(wide), scale));
  }

  if constexpr (N == 1)
    vst1q_lane_u32(reinterpret_cast<u32*>(to), vreinterpretq_u32_u8(out), 0);
  else
    vst1_u8(to, vget_low_u8(out));
  if constexpr (N == 3)
    vst1q_lane_u32(reinterpret_cast<u32*>(to + 8), vreinterpretq_u32_u8(out), 2);
}

template <typename Index, bool Skips, typename T, int N>
bool Floats(const u8* src, u8* dst, ptrdiff_t src_stride, ptrdiff_t dst_stride, int count,
            const u8* array, u32 array_stride, float scale)
{
  const float32x4_t scales = vdupq_n_f32(scale);
  return ForEach<Index, Skips>(
      src, dst, src_stride, dst_stride, count, array, array_stride,
      [scales](const u8* from, u8* to) { LoadFloats<T, N>(from, to, scales); });
}

template <typename Index, ColorFormat Format>
bool Color(const u8* src, u8* dst, ptrdiff_t src_stride, ptrdiff_t dst_stride, int count,
           const u8* array, u32 array_stride, float scale)
{
  return ForEach<Index, false>(
      src, dst, src_stride, dst_stride, count, array, array_stride,
      [](const u8* from, u8* to) { Write(to, VertexLoader_Color::Read<Format>(from)); });
}

bool PositionMatrix(const u8* src, u8* dst, ptrdiff_t src_stride, ptrdiff_t dst_stride, int count,
                    const u8* array, u32 array_stride, float scale)
{
  return ForEach<Direct, false>(src, dst, src_stride, dst_stride, count, array, array_stride,
                                [](const u8* from, u8* to) { Write<u32>(to, *from & 0x3f); });
}

bool TextureMatrix(const u8* src, u8* dst, ptrdiff_t src_stride, ptrdiff_t dst_stride, int count,
                   const u8* array, u32 array_stride, float scale)
{
  return ForEach<Direct, false>(
      src, dst, src_stride, dst_stride, count, array, array_stride,
      [](const u8* from, u8* to) { Write(to, static_cast<float>(*from & 0x3f)); });
}

template <typename T>
bool Zeros(const u8* src, u8* dst, ptrdiff_t src_stride, ptrdiff_t dst_stride, int count,
           const u8* array, u32 array_stride, float scale)
{
  return ForEach<Direct, false>(src, dst, src_stride, dst_stride, count, array, array_stride,
                                [](const u8*, u8* to) { Write<T>(to, 0); });
}

template <typename Index, bool Skips, int N>
Load FloatsOf(ComponentFormat format)
{
  switch (format)
  {
  case ComponentFormat::UByte:
    return Floats<Index, Skips, u8, N>;
  case ComponentFormat::Byte:
    return Floats<Index, Skips, s8, N>;
  case ComponentFormat::UShort:
    return Floats<Index, Skips, u16, N>;
  case ComponentFormat::Short:
    return Floats<Index, Skips, s16, N>;
  default:
    return Floats<Index, Skips, float, N>;
  }
}

template <int N, bool Skips = false>
Load FloatsOf(VertexComponentFormat type, ComponentFormat format)
{
  switch (type)
  {
  case VertexComponentFormat::Index8:
    return FloatsOf<u8, Skips, N>(format);
  case VertexComponentFormat::Index16:
    return FloatsOf<u16, Skips, N>(format);
  default:
    return FloatsOf<Direct, false, N>(format);
  }
}

template <typename Index>
Load ColorOf(ColorFormat format)
{
  switch (format)
  {
  case ColorFormat::RGB565:
    return Color<Index, ColorFormat::RGB565>;
  case ColorFormat::RGB888:
    return Color<Index, ColorFormat::RGB888>;
  case ColorFormat::RGB888x:
    return Color<Index, ColorFormat::RGB888x>;
  case ColorFormat::RGBA4444:
    return Color<Index, ColorFormat::RGBA4444>;
  case ColorFormat::RGBA6666:
    return Color<Index, ColorFormat::RGBA6666>;
  default:
    return Color<Index, ColorFormat::RGBA8888>;
  }
}

struct Absent
{
};

template <typename Index>
constexpr VertexComponentFormat FORMAT_OF =
    std::is_same_v<Index, Absent> ? VertexComponentFormat::NotPresent :
    std::is_same_v<Index, Direct> ? VertexComponentFormat::Direct :
    std::is_same_v<Index, u8>     ? VertexComponentFormat::Index8 :
                                    VertexComponentFormat::Index16;

// Whole vertices: a position matrix, a position of PosN floats, a normal, a color and TexN texture
// coordinates, each by its Index
template <bool Matrix, typename Pos, int PosN, typename Normal, typename Rgba, typename Tex,
          int TexN>
bool Whole(const u8* src, u8* dst, int count)
{
  struct Array
  {
    const u8* base;
    u32 stride;
  };
  const auto array = [](CPArray which) {
    return Array{VertexLoaderManager::cached_arraybases[which],
                 g_main_cp_state.array_strides[which]};
  };
  const Array pos = array(CPArray::Position), normal = array(CPArray::Normal),
              color = array(CPArray::Color0), tex0 = array(CPArray::TexCoord0),
              tex1 = array(CPArray::TexCoord1);
  const float32x4_t unscaled = vdupq_n_f32(1);
#pragma clang loop unroll(disable)
  do
  {
    // Where an attribute of `size` bytes is, `src` moved past what the vertex holds of it
    const auto next = [&src]<typename Index>(std::type_identity<Index>, const Array& in,
                                             u32 size) -> const u8* {
      if constexpr (std::is_same_v<Index, Direct>)
        return std::exchange(src, src + size);
      else
        return in.base +
               Common::FromBigEndian(Read<Index>(std::exchange(src, src + sizeof(Index)))) *
                   in.stride;
    };
    const auto floats = [&]<typename Index, int N>(std::type_identity<Index> index,
                                                   std::integral_constant<int, N>,
                                                   const Array& in) {
      LoadFloats<float, N>(next(index, in, N * sizeof(float)), dst, unscaled);
      dst += N * sizeof(float);
    };
    if constexpr (Matrix)
    {
      Write<u32>(dst, *src++ & 0x3f);
      dst += sizeof(u32);
    }
    if constexpr (!std::is_same_v<Pos, Direct>)
      if (Read<Pos>(src) == std::numeric_limits<Pos>::max()) [[unlikely]]
        return false;
    floats(std::type_identity<Pos>{}, std::integral_constant<int, PosN>{}, pos);
    if constexpr (!std::is_same_v<Normal, Absent>)
      floats(std::type_identity<Normal>{}, std::integral_constant<int, 3>{}, normal);
    if constexpr (!std::is_same_v<Rgba, Absent>)
    {
      Write(dst, Read<u32>(next(std::type_identity<Rgba>{}, color, sizeof(u32))));
      dst += sizeof(u32);
    }
    if constexpr (TexN > 0)
      floats(std::type_identity<Tex>{}, std::integral_constant<int, 2>{}, tex0);
    if constexpr (TexN > 1)
      floats(std::type_identity<Tex>{}, std::integral_constant<int, 2>{}, tex1);
  } while (--count != 0);
  return true;
}

// `then` of the one of Indices that `format` is, or null where it is none of them
template <typename... Indices, typename Then>
VertexLoaderColumns::LoadWhole Among(VertexComponentFormat format, Then then)
{
  VertexLoaderColumns::LoadWhole found = nullptr;
  ((FORMAT_OF<Indices> == format ? void(found = then(std::type_identity<Indices>{})) : void()),
   ...);
  return found;
}

// The loop that loads this format's vertices whole, or null
VertexLoaderColumns::LoadWhole FindWhole(const TVtxDesc& desc, const VAT& vat)
{
  const auto& low = desc.low;
  const auto& g0 = vat.g0;
  const u32 tex_coords = desc.high.Tex0Coord == VertexComponentFormat::NotPresent ? 0 :
                         desc.high.Tex1Coord == VertexComponentFormat::NotPresent ? 1 :
                                                                                    2;
  const auto floats = [&](u32 i) {
    return tex_coords <= i || (vat.GetTexFormat(i) == ComponentFormat::Float &&
                               vat.GetTexElements(i) == TexComponentCount::ST);
  };
  if (g0.PosFormat != ComponentFormat::Float ||
      (low.Normal != VertexComponentFormat::NotPresent &&
       (g0.NormalFormat != ComponentFormat::Float ||
        g0.NormalElements != NormalComponentCount::N)) ||
      (low.Color0 != VertexComponentFormat::NotPresent && g0.Color0Comp != ColorFormat::RGBA8888) ||
      low.Color1 != VertexComponentFormat::NotPresent || !floats(0) || !floats(1) ||
      (tex_coords == 2 && desc.high.Tex0Coord != desc.high.Tex1Coord) ||
      desc.high.Hex >> 2 * tex_coords != 0 || std::ranges::any_of(low.TexMatIdx, std::identity{}))
  {
    return nullptr;
  }
  const bool matrix = low.PosMatIdx, xy = g0.PosElements == CoordComponentCount::XY;
  const auto find = [&]<typename Pos, typename... Others>(std::type_identity<Pos>,
                                                          std::type_identity<Others>...) {
    return Among<Absent, Others...>(low.Normal, [&]<typename N>(std::type_identity<N>) {
      return Among<Absent, Others...>(low.Color0, [&]<typename C>(std::type_identity<C>) {
        const auto with = [&]<typename T, int TexN>(std::type_identity<T>,
                                                    std::integral_constant<int, TexN>) {
          return matrix ? (xy ? Whole<true, Pos, 2, N, C, T, TexN> :
                                Whole<true, Pos, 3, N, C, T, TexN>) :
                          (xy ? Whole<false, Pos, 2, N, C, T, TexN> :
                                Whole<false, Pos, 3, N, C, T, TexN>);
        };
        if (tex_coords == 0)
          return with(std::type_identity<Absent>{}, std::integral_constant<int, 0>{});
        return Among<Others...>(desc.high.Tex0Coord, [&]<typename T>(std::type_identity<T> index) {
          return tex_coords == 1 ? with(index, std::integral_constant<int, 1>{}) :
                                   with(index, std::integral_constant<int, 2>{});
        });
      });
    });
  };
  const std::type_identity<u8> index8;
  const std::type_identity<u16> index16;
  const std::type_identity<Direct> direct;
  switch (low.Position)
  {
  case VertexComponentFormat::Direct:
    return find(direct, direct);
  case VertexComponentFormat::Index8:
    return find(index8, index8, index16);
  default:
    return find(index16, index8, index16);
  }
}

constexpr std::array<std::array<float, 4>*, 3> NORMAL_CACHES = {
    &VertexLoaderManager::normal_cache, &VertexLoaderManager::tangent_cache,
    &VertexLoaderManager::binormal_cache};

Load ColorOf(VertexComponentFormat type, ColorFormat format)
{
  return type == VertexComponentFormat::Index8  ? ColorOf<u8>(format) :
         type == VertexComponentFormat::Index16 ? ColorOf<u16>(format) :
                                                  ColorOf<Direct>(format);
}
}  // namespace

VertexLoaderColumns::VertexLoaderColumns(const TVtxDesc& vtx_desc, const VAT& vtx_attr)
    : VertexLoader(vtx_desc, vtx_attr), m_whole(FindWhole(vtx_desc, vtx_attr))
{
  const auto& low = m_VtxDesc.low;
  const auto& g0 = m_VtxAttr.g0;
  u32 at = 0;  // in the vertex read
  if (low.PosMatIdx)
  {
    m_columns.push_back({PositionMatrix, at++, static_cast<u32>(m_native_vtx_decl.posmtx.offset), 0,
                         CPArray::Position, 0});
  }
  std::array<u32, 8> texture_matrix{};
  for (u32 i = 0; i < texture_matrix.size(); i++)
    if (low.TexMatIdx[i])
      texture_matrix[i] = at++;

  // First of those that can find a vertex to skip: the software loader then takes the draw
  m_columns.push_back(
      {g0.PosElements == CoordComponentCount::XY ? FloatsOf<2, true>(low.Position, g0.PosFormat) :
                                                   FloatsOf<3, true>(low.Position, g0.PosFormat),
       at, static_cast<u32>(m_native_vtx_decl.position.offset), 0, CPArray::Position, m_posScale});
  at += VertexLoader_Position::GetSize(low.Position, g0.PosFormat, g0.PosElements);

  if (low.Normal != VertexComponentFormat::NotPresent)
  {
    const u32 size = VertexLoader_Normal::GetSize(low.Normal, g0.NormalFormat, g0.NormalElements,
                                                  g0.NormalIndex3);
    const u32 vectors = g0.NormalElements == NormalComponentCount::NTB ? 3 : 1;
    const u32 vector_size = 3 * GetElementSize(g0.NormalFormat);
    const bool indexed = IsIndexed(low.Normal);
    // What VertexLoader_Normal's FracAdjust divides by
    const bool is_signed =
        g0.NormalFormat == ComponentFormat::Byte || g0.NormalFormat == ComponentFormat::Short;
    const u32 bits = 8 * GetElementSize(g0.NormalFormat) - (is_signed ? 2 : 1);
    for (u32 i = 0; i < vectors; i++)
    {
      // Each vector's own index, or the one they share, or its own place
      const u32 from = !indexed ? i * vector_size : g0.NormalIndex3 ? i * size / vectors : 0;
      m_columns.push_back({FloatsOf<3>(low.Normal, g0.NormalFormat), at + from,
                           static_cast<u32>(m_native_vtx_decl.normals[i].offset),
                           indexed ? i * vector_size : 0, CPArray::Normal,
                           1.f / static_cast<float>(1u << bits)});
    }
    at += size;
  }

  for (u8 i = 0; i < low.Color.Size(); i++)
  {
    if (low.Color[i] == VertexComponentFormat::NotPresent)
      continue;
    const ColorFormat format = m_VtxAttr.GetColorFormat(i);
    m_columns.push_back({ColorOf(low.Color[i], format), at,
                         static_cast<u32>(m_native_vtx_decl.colors[i].offset), 0,
                         CPArray::Color0 + i, 0});
    at += VertexLoader_Color::GetSize(low.Color[i], format);
  }

  for (u8 i = 0; i < m_VtxDesc.high.TexCoord.Size(); i++)
  {
    const VertexComponentFormat type = m_VtxDesc.high.TexCoord[i];
    const ComponentFormat format = m_VtxAttr.GetTexFormat(i);
    const TexComponentCount elements = m_VtxAttr.GetTexElements(i);
    const u32 to = static_cast<u32>(m_native_vtx_decl.texcoords[i].offset);
    const bool present = type != VertexComponentFormat::NotPresent;
    if (present)
    {
      m_columns.push_back(
          {elements == TexComponentCount::S ? FloatsOf<1>(type, format) : FloatsOf<2>(type, format),
           at, to, 0, CPArray::TexCoord0 + i, m_tcScale[i]});
      at += VertexLoader_TextCoord::GetSize(type, format, elements);
    }
    if (low.TexMatIdx[i])
    {
      // s, t and the matrix: what is not read is 0
      if (!present)
        m_columns.push_back({Zeros<u64>, 0, to, 0, CPArray::Position, 0});
      else if (elements == TexComponentCount::S)
        m_columns.push_back({Zeros<u32>, 0, to + 4, 0, CPArray::Position, 0});
      m_columns.push_back({TextureMatrix, texture_matrix[i], to + 8, 0, CPArray::Position, 0});
    }
  }
  ASSERT(at == m_vertex_size);
}

bool VertexLoaderColumns::LoadColumns(const u8* src, u8* dst, int count) const
{
  return std::ranges::all_of(m_columns, [&](const Column& c) {
    // (an array the format does not index may have no base)
    const u8* const array = VertexLoaderManager::cached_arraybases[c.array] + c.array_offset;
    return c.load(src + c.src_offset, dst + c.dst_offset, m_vertex_size, m_native_vtx_decl.stride,
                  count, array, g_main_cp_state.array_strides[c.array], c.scale);
  });
}

int VertexLoaderColumns::RunVertices(const u8* src, u8* dst, int count)
{
  if (!(m_whole ? m_whole(src, dst, count) : LoadColumns(src, dst, count)))
    return VertexLoader::RunVertices(src, dst, count);

  const int stride = m_native_vtx_decl.stride;
  // For zfreeze, the last three vertices, the last of them first
  const PortableVertexDeclaration& to = m_native_vtx_decl;
  const u8* vertex = dst + (count - 1) * stride;
  for (u32 i = 0; i < 3; i++)
  {
    if (to.normals[i].enable)
      std::memcpy(NORMAL_CACHES[i]->data(), vertex + to.normals[i].offset, 3 * sizeof(float));
  }
  for (int i = 0; i < std::min(count, 3); i++, vertex -= stride)
  {
    float* const position = VertexLoaderManager::position_cache[i].data();
    std::memcpy(position, vertex + to.position.offset, 2 * sizeof(float));
    if (to.position.components == 3)
      std::memcpy(position + 2, vertex + to.position.offset + 2 * sizeof(float), sizeof(float));
    if (to.posmtx.enable)
    {
      std::memcpy(&VertexLoaderManager::position_matrix_index_cache[i], vertex + to.posmtx.offset,
                  sizeof(u32));
    }
  }

  m_numLoadedVertices += count;
  return count;
}
