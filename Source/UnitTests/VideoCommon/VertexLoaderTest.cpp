// Copyright 2014 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <tuple>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <fmt/format.h>
#include <gtest/gtest.h>  // NOLINT

#include "Common/MathUtil.h"
#include "Common/Swap.h"
#include "VideoCommon/CPMemory.h"
#include "VideoCommon/DataReader.h"
#include "VideoCommon/OpcodeDecoding.h"
#include "VideoCommon/VertexLoader.h"
#include "VideoCommon/VertexLoaderBase.h"
#ifdef _M_ARM_64
#include "VideoCommon/VertexLoaderColumns.h"
#endif
#include "VideoCommon/VertexLoaderManager.h"
#include "VideoCommon/VertexLoader_Color.h"

TEST(VertexLoaderUID, UniqueEnough)
{
  std::unordered_set<VertexLoaderUID> uids;

  TVtxDesc vtx_desc;
  VAT vat;
  uids.insert(VertexLoaderUID(vtx_desc, vat));

  vtx_desc.low.Hex = 0x76543210;
  vtx_desc.high.Hex = 0xFEDCBA98;
  EXPECT_FALSE(uids.contains(VertexLoaderUID(vtx_desc, vat)));
  uids.insert(VertexLoaderUID(vtx_desc, vat));

  vat.g0.Hex = 0xFFFFFFFF;
  vat.g1.Hex = 0xFFFFFFFF;
  vat.g2.Hex = 0xFFFFFFFF;
  EXPECT_FALSE(uids.contains(VertexLoaderUID(vtx_desc, vat)));
  uids.insert(VertexLoaderUID(vtx_desc, vat));
}

static u8 input_memory[16 * 1024 * 1024];
static u8 output_memory[16 * 1024 * 1024];

class VertexLoaderTest : public testing::Test
{
protected:
  void SetUp() override
  {
    memset(input_memory, 0, sizeof(input_memory));
    memset(output_memory, 0xFF, sizeof(input_memory));

    m_vtx_desc.low.Hex = 0;
    m_vtx_desc.high.Hex = 0;

    m_vtx_attr.g0.Hex = 0;
    m_vtx_attr.g1.Hex = 0;
    m_vtx_attr.g2.Hex = 0;

    m_loader = nullptr;

    ResetPointers();
  }

  void CreateAndCheckSizes(size_t input_size, size_t output_size)
  {
    m_loader = VertexLoaderBase::CreateVertexLoader(m_vtx_desc, m_vtx_attr);
    ASSERT_EQ(input_size, m_loader->m_vertex_size);
    ASSERT_EQ((int)output_size, m_loader->m_native_vtx_decl.stride);
  }

  template <typename T>
  void Input(T val)
  {
    // Write swapped.
    m_src.Write<T, true>(val);
  }

  void ExpectOut(float expected)
  {
    // Read unswapped.
    const float actual = m_dst.Read<float, false>();

    if (!actual || std::isnan(actual))
      EXPECT_EQ(std::bit_cast<u32>(expected), std::bit_cast<u32>(actual));
    else
      EXPECT_EQ(expected, actual);
  }

  void RunVertices(int count, int expected_count = -1)
  {
    if (expected_count == -1)
      expected_count = count;
    ResetPointers();
    int actual_count = m_loader->RunVertices(m_src.GetPointer(), m_dst.GetPointer(), count);
    EXPECT_EQ(actual_count, expected_count);
  }

  void ResetPointers()
  {
    m_src = DataReader(input_memory, input_memory + sizeof(input_memory));
    m_dst = DataReader(output_memory, output_memory + sizeof(output_memory));
  }

  DataReader m_src;
  DataReader m_dst;

  TVtxDesc m_vtx_desc;
  VAT m_vtx_attr;
  std::unique_ptr<VertexLoaderBase> m_loader;
};

class VertexLoaderParamTest
    : public VertexLoaderTest,
      public ::testing::WithParamInterface<
          std::tuple<VertexComponentFormat, ComponentFormat, CoordComponentCount, int>>
{
};
INSTANTIATE_TEST_SUITE_P(
    AllCombinations, VertexLoaderParamTest,
    ::testing::Combine(
        ::testing::Values(VertexComponentFormat::Direct, VertexComponentFormat::Index8,
                          VertexComponentFormat::Index16),
        ::testing::Values(ComponentFormat::UByte, ComponentFormat::Byte, ComponentFormat::UShort,
                          ComponentFormat::Short, ComponentFormat::Float,
                          ComponentFormat::InvalidFloat5, ComponentFormat::InvalidFloat6,
                          ComponentFormat::InvalidFloat7),
        ::testing::Values(CoordComponentCount::XY, CoordComponentCount::XYZ),
        ::testing::Values(0, 1, 31)  // frac
        ));

TEST_P(VertexLoaderParamTest, PositionAll)
{
  auto [addr, format, elements, frac] = GetParam();
  this->m_vtx_desc.low.Position = addr;
  this->m_vtx_attr.g0.PosFormat = format;
  this->m_vtx_attr.g0.PosElements = elements;
  this->m_vtx_attr.g0.PosFrac = frac;
  this->m_vtx_attr.g0.ByteDequant = true;
  const u32 elem_size = GetElementSize(format);
  const u32 elem_count = elements == CoordComponentCount::XY ? 2 : 3;

  std::vector<float> values = {
      std::numeric_limits<float>::lowest(),
      std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::min(),
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),
      -0x8000,
      -0x80,
      -1,
      -0.0,
      0,
      1,
      123,
      0x7F,
      0xFF,
      0x7FFF,
      0xFFFF,
      12345678,
  };
  ASSERT_EQ(0u, values.size() % 2);
  ASSERT_EQ(0u, values.size() % 3);

  int count = (int)values.size() / elem_count;
  size_t input_size = elem_count * elem_size;
  if (IsIndexed(addr))
  {
    input_size = addr == VertexComponentFormat::Index8 ? 1 : 2;
    for (int i = 0; i < count; i++)
    {
      if (addr == VertexComponentFormat::Index8)
        Input<u8>(i);
      else
        Input<u16>(i);
    }
    VertexLoaderManager::cached_arraybases[CPArray::Position] = m_src.GetPointer();
    g_main_cp_state.array_strides[CPArray::Position] = elem_count * elem_size;
  }
  CreateAndCheckSizes(input_size, elem_count * sizeof(float));
  for (float value : values)
  {
    switch (format)
    {
    case ComponentFormat::UByte:
      Input(MathUtil::SaturatingCast<u8>(value));
      break;
    case ComponentFormat::Byte:
      Input(MathUtil::SaturatingCast<s8>(value));
      break;
    case ComponentFormat::UShort:
      Input(MathUtil::SaturatingCast<u16>(value));
      break;
    case ComponentFormat::Short:
      Input(MathUtil::SaturatingCast<s16>(value));
      break;
    case ComponentFormat::Float:
    case ComponentFormat::InvalidFloat5:
    case ComponentFormat::InvalidFloat6:
    case ComponentFormat::InvalidFloat7:
      Input(value);
      break;
    }
  }

  RunVertices(count);

  float scale = 1.f / (1u << (format >= ComponentFormat::Float ? 0 : frac));
  for (auto iter = values.begin(); iter != values.end();)
  {
    float f, g;
    switch (format)
    {
    case ComponentFormat::UByte:
      f = MathUtil::SaturatingCast<u8>(*iter++);
      g = MathUtil::SaturatingCast<u8>(*iter++);
      break;
    case ComponentFormat::Byte:
      f = MathUtil::SaturatingCast<s8>(*iter++);
      g = MathUtil::SaturatingCast<s8>(*iter++);
      break;
    case ComponentFormat::UShort:
      f = MathUtil::SaturatingCast<u16>(*iter++);
      g = MathUtil::SaturatingCast<u16>(*iter++);
      break;
    case ComponentFormat::Short:
      f = MathUtil::SaturatingCast<s16>(*iter++);
      g = MathUtil::SaturatingCast<s16>(*iter++);
      break;
    case ComponentFormat::Float:
    case ComponentFormat::InvalidFloat5:
    case ComponentFormat::InvalidFloat6:
    case ComponentFormat::InvalidFloat7:
      f = *iter++;
      g = *iter++;
      break;
    default:
      FAIL() << "Unknown format";
    }
    ExpectOut(f * scale);
    ExpectOut(g * scale);
  }
}

TEST_F(VertexLoaderTest, PositionIndex16FloatXY)
{
  m_vtx_desc.low.Position = VertexComponentFormat::Index16;
  m_vtx_attr.g0.PosFormat = ComponentFormat::Float;
  CreateAndCheckSizes(sizeof(u16), 2 * sizeof(float));
  Input<u16>(1);
  Input<u16>(0);
  VertexLoaderManager::cached_arraybases[CPArray::Position] = m_src.GetPointer();
  g_main_cp_state.array_strides[CPArray::Position] = sizeof(float);  // ;)
  Input(1.f);
  Input(2.f);
  Input(3.f);
  RunVertices(2);
  ExpectOut(2);
  ExpectOut(3);
  ExpectOut(1);
  ExpectOut(2);
}

class VertexLoaderSpeedTest : public VertexLoaderTest,
                              public ::testing::WithParamInterface<std::tuple<ComponentFormat, int>>
{
};
INSTANTIATE_TEST_SUITE_P(
    FormatsAndElements, VertexLoaderSpeedTest,
    ::testing::Combine(::testing::Values(ComponentFormat::UByte, ComponentFormat::Byte,
                                         ComponentFormat::UShort, ComponentFormat::Short,
                                         ComponentFormat::Float),
                       ::testing::Values(0, 1)));

TEST_P(VertexLoaderSpeedTest, PositionDirectAll)
{
  auto [format, elements_i] = GetParam();
  CoordComponentCount elements = static_cast<CoordComponentCount>(elements_i);
  fmt::print("format: {}, elements: {}\n", format, elements);
  const u32 elem_count = elements == CoordComponentCount::XY ? 2 : 3;
  m_vtx_desc.low.Position = VertexComponentFormat::Direct;
  m_vtx_attr.g0.PosFormat = format;
  m_vtx_attr.g0.PosElements = elements;
  const size_t elem_size = GetElementSize(format);
  CreateAndCheckSizes(elem_count * elem_size, elem_count * sizeof(float));
  for (int i = 0; i < 1000; ++i)
    RunVertices(100000);
}

TEST_P(VertexLoaderSpeedTest, TexCoordSingleElement)
{
  auto [format, elements_i] = GetParam();
  TexComponentCount elements = static_cast<TexComponentCount>(elements_i);
  fmt::print("format: {}, elements: {}\n", format, elements);
  const u32 elem_count = elements == TexComponentCount::S ? 1 : 2;
  m_vtx_desc.low.Position = VertexComponentFormat::Direct;
  m_vtx_attr.g0.PosFormat = ComponentFormat::Byte;
  m_vtx_desc.high.Tex0Coord = VertexComponentFormat::Direct;
  m_vtx_attr.g0.Tex0CoordFormat = format;
  m_vtx_attr.g0.Tex0CoordElements = elements;
  const size_t elem_size = GetElementSize(format);
  CreateAndCheckSizes(2 * sizeof(s8) + elem_count * elem_size,
                      2 * sizeof(float) + elem_count * sizeof(float));
  for (int i = 0; i < 1000; ++i)
    RunVertices(100000);
}

TEST_F(VertexLoaderTest, LargeFloatVertexSpeed)
{
  // Enables most attributes in floating point indexed mode to test speed.
  m_vtx_desc.low.PosMatIdx = true;
  m_vtx_desc.low.Tex0MatIdx = true;
  m_vtx_desc.low.Tex1MatIdx = true;
  m_vtx_desc.low.Tex2MatIdx = true;
  m_vtx_desc.low.Tex3MatIdx = true;
  m_vtx_desc.low.Tex4MatIdx = true;
  m_vtx_desc.low.Tex5MatIdx = true;
  m_vtx_desc.low.Tex6MatIdx = true;
  m_vtx_desc.low.Tex7MatIdx = true;
  m_vtx_desc.low.Position = VertexComponentFormat::Index16;
  m_vtx_desc.low.Normal = VertexComponentFormat::Index16;
  m_vtx_desc.low.Color0 = VertexComponentFormat::Index16;
  m_vtx_desc.low.Color1 = VertexComponentFormat::Index16;
  m_vtx_desc.high.Tex0Coord = VertexComponentFormat::Index16;
  m_vtx_desc.high.Tex1Coord = VertexComponentFormat::Index16;
  m_vtx_desc.high.Tex2Coord = VertexComponentFormat::Index16;
  m_vtx_desc.high.Tex3Coord = VertexComponentFormat::Index16;
  m_vtx_desc.high.Tex4Coord = VertexComponentFormat::Index16;
  m_vtx_desc.high.Tex5Coord = VertexComponentFormat::Index16;
  m_vtx_desc.high.Tex6Coord = VertexComponentFormat::Index16;
  m_vtx_desc.high.Tex7Coord = VertexComponentFormat::Index16;

  m_vtx_attr.g0.PosElements = CoordComponentCount::XYZ;
  m_vtx_attr.g0.PosFormat = ComponentFormat::Float;
  m_vtx_attr.g0.NormalElements = NormalComponentCount::NTB;
  m_vtx_attr.g0.NormalFormat = ComponentFormat::Float;
  m_vtx_attr.g0.Color0Elements = ColorComponentCount::RGBA;
  m_vtx_attr.g0.Color0Comp = ColorFormat::RGBA8888;
  m_vtx_attr.g0.Color1Elements = ColorComponentCount::RGBA;
  m_vtx_attr.g0.Color1Comp = ColorFormat::RGBA8888;
  m_vtx_attr.g0.Tex0CoordElements = TexComponentCount::ST;
  m_vtx_attr.g0.Tex0CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g1.Tex1CoordElements = TexComponentCount::ST;
  m_vtx_attr.g1.Tex1CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g1.Tex2CoordElements = TexComponentCount::ST;
  m_vtx_attr.g1.Tex2CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g1.Tex3CoordElements = TexComponentCount::ST;
  m_vtx_attr.g1.Tex3CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g1.Tex4CoordElements = TexComponentCount::ST;
  m_vtx_attr.g1.Tex4CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g2.Tex5CoordElements = TexComponentCount::ST;
  m_vtx_attr.g2.Tex5CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g2.Tex6CoordElements = TexComponentCount::ST;
  m_vtx_attr.g2.Tex6CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g2.Tex7CoordElements = TexComponentCount::ST;
  m_vtx_attr.g2.Tex7CoordFormat = ComponentFormat::Float;

  CreateAndCheckSizes(33, 156);

  for (int i = 0; i < NUM_VERTEX_COMPONENT_ARRAYS; i++)
  {
    VertexLoaderManager::cached_arraybases[static_cast<CPArray>(i)] = m_src.GetPointer();
    g_main_cp_state.array_strides[static_cast<CPArray>(i)] = 129;
  }

  // This test is only done 100x in a row since it's ~20x slower using the
  // current vertex loader implementation.
  for (int i = 0; i < 100; ++i)
    RunVertices(100000);
}

TEST_F(VertexLoaderTest, DirectAllComponents)
{
  m_vtx_desc.low.PosMatIdx = true;
  m_vtx_desc.low.Tex0MatIdx = true;
  m_vtx_desc.low.Tex1MatIdx = true;
  m_vtx_desc.low.Tex2MatIdx = true;
  m_vtx_desc.low.Tex3MatIdx = true;
  m_vtx_desc.low.Tex4MatIdx = true;
  m_vtx_desc.low.Tex5MatIdx = true;
  m_vtx_desc.low.Tex6MatIdx = true;
  m_vtx_desc.low.Tex7MatIdx = true;
  m_vtx_desc.low.Position = VertexComponentFormat::Direct;
  m_vtx_desc.low.Normal = VertexComponentFormat::Direct;
  m_vtx_desc.low.Color0 = VertexComponentFormat::Direct;
  m_vtx_desc.low.Color1 = VertexComponentFormat::Direct;
  m_vtx_desc.high.Tex0Coord = VertexComponentFormat::Direct;
  m_vtx_desc.high.Tex1Coord = VertexComponentFormat::Direct;
  m_vtx_desc.high.Tex2Coord = VertexComponentFormat::Direct;
  m_vtx_desc.high.Tex3Coord = VertexComponentFormat::Direct;
  m_vtx_desc.high.Tex4Coord = VertexComponentFormat::Direct;
  m_vtx_desc.high.Tex5Coord = VertexComponentFormat::Direct;
  m_vtx_desc.high.Tex6Coord = VertexComponentFormat::Direct;
  m_vtx_desc.high.Tex7Coord = VertexComponentFormat::Direct;

  m_vtx_attr.g0.PosElements = CoordComponentCount::XYZ;
  m_vtx_attr.g0.PosFormat = ComponentFormat::Float;
  m_vtx_attr.g0.NormalElements = NormalComponentCount::NTB;
  m_vtx_attr.g0.NormalFormat = ComponentFormat::Float;
  m_vtx_attr.g0.Color0Elements = ColorComponentCount::RGBA;
  m_vtx_attr.g0.Color0Comp = ColorFormat::RGBA8888;
  m_vtx_attr.g0.Color1Elements = ColorComponentCount::RGBA;
  m_vtx_attr.g0.Color1Comp = ColorFormat::RGBA8888;
  m_vtx_attr.g0.Tex0CoordElements = TexComponentCount::ST;
  m_vtx_attr.g0.Tex0CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g1.Tex1CoordElements = TexComponentCount::ST;
  m_vtx_attr.g1.Tex1CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g1.Tex2CoordElements = TexComponentCount::ST;
  m_vtx_attr.g1.Tex2CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g1.Tex3CoordElements = TexComponentCount::ST;
  m_vtx_attr.g1.Tex3CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g1.Tex4CoordElements = TexComponentCount::ST;
  m_vtx_attr.g1.Tex4CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g2.Tex5CoordElements = TexComponentCount::ST;
  m_vtx_attr.g2.Tex5CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g2.Tex6CoordElements = TexComponentCount::ST;
  m_vtx_attr.g2.Tex6CoordFormat = ComponentFormat::Float;
  m_vtx_attr.g2.Tex7CoordElements = TexComponentCount::ST;
  m_vtx_attr.g2.Tex7CoordFormat = ComponentFormat::Float;

  CreateAndCheckSizes(129, 39 * sizeof(float));

  // Pos matrix idx
  Input<u8>(20);
  // Tex matrix idx
  Input<u8>(0);
  Input<u8>(1);
  Input<u8>(2);
  Input<u8>(3);
  Input<u8>(4);
  Input<u8>(5);
  Input<u8>(6);
  Input<u8>(7);
  // Position
  Input(-1.0f);
  Input(-2.0f);
  Input(-3.0f);
  // Normal
  Input(-4.0f);
  Input(-5.0f);
  Input(-6.0f);
  // Tangent
  Input(-7.0f);
  Input(-8.0f);
  Input(-9.0f);
  // Binormal
  Input(-10.0f);
  Input(-11.0f);
  Input(-12.0f);
  // Colors
  Input<u32>(0x01234567);
  Input<u32>(0x89abcdef);
  // Texture coordinates
  Input(0.1f);
  Input(-0.9f);
  Input(1.1f);
  Input(-1.9f);
  Input(2.1f);
  Input(-2.9f);
  Input(3.1f);
  Input(-3.9f);
  Input(4.1f);
  Input(-4.9f);
  Input(5.1f);
  Input(-5.9f);
  Input(6.1f);
  Input(-6.9f);
  Input(7.1f);
  Input(-7.9f);

  RunVertices(1);

  // Position matrix
  ASSERT_EQ(m_loader->m_native_vtx_decl.posmtx.offset, 0 * sizeof(float));
  EXPECT_EQ((m_dst.Read<u32, false>()), 20u);
  // Position
  ASSERT_EQ(m_loader->m_native_vtx_decl.position.offset, 1 * sizeof(float));
  ExpectOut(-1.0f);
  ExpectOut(-2.0f);
  ExpectOut(-3.0f);
  // Normal
  ASSERT_EQ(m_loader->m_native_vtx_decl.normals[0].offset, 4 * sizeof(float));
  ExpectOut(-4.0f);
  ExpectOut(-5.0f);
  ExpectOut(-6.0f);
  // Tangent
  ASSERT_EQ(m_loader->m_native_vtx_decl.normals[1].offset, 7 * sizeof(float));
  ExpectOut(-7.0f);
  ExpectOut(-8.0f);
  ExpectOut(-9.0f);
  // Binormal
  ASSERT_EQ(m_loader->m_native_vtx_decl.normals[2].offset, 10 * sizeof(float));
  ExpectOut(-10.0f);
  ExpectOut(-11.0f);
  ExpectOut(-12.0f);
  // Colors
  ASSERT_EQ(m_loader->m_native_vtx_decl.colors[0].offset, 13 * sizeof(float));
  EXPECT_EQ((m_dst.Read<u32, true>()), 0x01234567u);
  ASSERT_EQ(m_loader->m_native_vtx_decl.colors[1].offset, 14 * sizeof(float));
  EXPECT_EQ((m_dst.Read<u32, true>()), 0x89abcdefu);
  // Texture coordinates and matrices (interleaved)
  ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[0].offset, 15 * sizeof(float));
  ExpectOut(0.1f);   // S
  ExpectOut(-0.9f);  // T
  ExpectOut(0.0f);   // matrix (yes, a float)
  ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[1].offset, 18 * sizeof(float));
  ExpectOut(1.1f);
  ExpectOut(-1.9f);
  ExpectOut(1.0f);
  ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[2].offset, 21 * sizeof(float));
  ExpectOut(2.1f);
  ExpectOut(-2.9f);
  ExpectOut(2.0f);
  ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[3].offset, 24 * sizeof(float));
  ExpectOut(3.1f);
  ExpectOut(-3.9f);
  ExpectOut(3.0f);
  ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[4].offset, 27 * sizeof(float));
  ExpectOut(4.1f);
  ExpectOut(-4.9f);
  ExpectOut(4.0f);
  ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[5].offset, 30 * sizeof(float));
  ExpectOut(5.1f);
  ExpectOut(-5.9f);
  ExpectOut(5.0f);
  ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[6].offset, 33 * sizeof(float));
  ExpectOut(6.1f);
  ExpectOut(-6.9f);
  ExpectOut(6.0f);
  ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[7].offset, 36 * sizeof(float));
  ExpectOut(7.1f);
  ExpectOut(-7.9f);
  ExpectOut(7.0f);
}

class VertexLoaderNormalTest
    : public VertexLoaderTest,
      public ::testing::WithParamInterface<
          std::tuple<VertexComponentFormat, ComponentFormat, NormalComponentCount, bool>>
{
};
INSTANTIATE_TEST_SUITE_P(
    AllCombinations, VertexLoaderNormalTest,
    ::testing::Combine(
        ::testing::Values(VertexComponentFormat::NotPresent, VertexComponentFormat::Direct,
                          VertexComponentFormat::Index8, VertexComponentFormat::Index16),
        ::testing::Values(ComponentFormat::UByte, ComponentFormat::Byte, ComponentFormat::UShort,
                          ComponentFormat::Short, ComponentFormat::Float,
                          ComponentFormat::InvalidFloat5, ComponentFormat::InvalidFloat6,
                          ComponentFormat::InvalidFloat7),
        ::testing::Values(NormalComponentCount::N, NormalComponentCount::NTB),
        ::testing::Values(false, true)));

TEST_P(VertexLoaderNormalTest, NormalAll)
{
  auto [addr, format, elements, index3] = GetParam();

  m_vtx_desc.low.Position = VertexComponentFormat::Direct;
  m_vtx_attr.g0.PosFormat = ComponentFormat::Float;
  m_vtx_attr.g0.PosElements = CoordComponentCount::XY;
  m_vtx_attr.g0.PosFrac = 0;
  m_vtx_desc.low.Normal = addr;
  m_vtx_attr.g0.NormalFormat = format;
  m_vtx_attr.g0.NormalElements = elements;
  m_vtx_attr.g0.NormalIndex3 = index3;

  const u32 in_size = [&]() -> u32 {
    if (addr == VertexComponentFormat::NotPresent)
      return 0;

    if (IsIndexed(addr))
    {
      const u32 base_size = (addr == VertexComponentFormat::Index8) ? 1 : 2;
      if (elements == NormalComponentCount::NTB)
        return (index3 ? 3 : 1) * base_size;
      else
        return 1 * base_size;
    }
    else
    {
      const u32 base_count = (elements == NormalComponentCount::NTB) ? 9 : 3;
      const u32 base_size = GetElementSize(format);
      return base_count * base_size;
    }
  }();
  const u32 out_size = [&]() -> u32 {
    if (addr == VertexComponentFormat::NotPresent)
      return 0;

    const u32 base_count = (elements == NormalComponentCount::NTB) ? 9 : 3;
    return base_count * sizeof(float);
  }();

  CreateAndCheckSizes(2 * sizeof(float) + in_size, 2 * sizeof(float) + out_size);

  auto input_with_expected_type = [&](float value) {
    switch (format)
    {
    case ComponentFormat::UByte:
      Input<u8>(value * (1 << 7));
      break;
    case ComponentFormat::Byte:
      Input<s8>(value * (1 << 6));
      break;
    case ComponentFormat::UShort:
      Input<u16>(value * (1 << 15));
      break;
    case ComponentFormat::Short:
      Input<s16>(value * (1 << 14));
      break;
    case ComponentFormat::Float:
    case ComponentFormat::InvalidFloat5:
    case ComponentFormat::InvalidFloat6:
    case ComponentFormat::InvalidFloat7:
      Input<float>(value);
      break;
    }
  };

  auto create_normal = [&](int counter_base) {
    if (addr == VertexComponentFormat::Direct)
    {
      input_with_expected_type(counter_base / 32.f);
      input_with_expected_type((counter_base + 1) / 32.f);
      input_with_expected_type((counter_base + 2) / 32.f);
    }
    else if (addr == VertexComponentFormat::Index8)
    {
      // We set up arrays so that this works
      Input<u8>(counter_base);
    }
    else if (addr == VertexComponentFormat::Index16)
    {
      Input<u16>(counter_base);
    }
    // Do nothing for NotPresent
  };
  auto create_tangent_and_binormal = [&](int counter_base) {
    if (IsIndexed(addr))
    {
      // With NormalIndex3, specifying the same index 3 times should give the same result
      // as specifying one index in non-index3 mode (as the index is biased by bytes).
      // If index3 is disabled, we don't want to write any more indices.
      if (index3)
      {
        // Tangent
        create_normal(counter_base);
        // Binormal
        create_normal(counter_base);
      }
    }
    else
    {
      // Tangent
      create_normal(counter_base + 3);
      // Binormal
      create_normal(counter_base + 6);
    }
  };

  // Create our two vertices
  // Position 1
  Input(4.0f);
  Input(8.0f);
  // Normal 1
  create_normal(1);
  if (elements == NormalComponentCount::NTB)
  {
    create_tangent_and_binormal(1);
  }

  // Position 2
  Input(6.0f);
  Input(12.0f);
  // Normal 1
  create_normal(10);
  if (elements == NormalComponentCount::NTB)
  {
    create_tangent_and_binormal(10);
  }

  // Create an array for indexed representations
  for (int i = 0; i < NUM_VERTEX_COMPONENT_ARRAYS; i++)
  {
    VertexLoaderManager::cached_arraybases[static_cast<CPArray>(i)] = m_src.GetPointer();
    g_main_cp_state.array_strides[static_cast<CPArray>(i)] = GetElementSize(format);
  }

  for (int i = 0; i < 32; i++)
    input_with_expected_type(i / 32.f);

  // Pre-fill these values to detect if they're modified
  VertexLoaderManager::normal_cache = {-42.f, -43.f, -44.f, -45.f};
  VertexLoaderManager::binormal_cache = {42.f, 43.f, 44.f, 45.f};
  VertexLoaderManager::tangent_cache = {46.f, 47.f, 48.f, 49.f};

  RunVertices(2);

  // First vertex, position
  ExpectOut(4.0f);
  ExpectOut(8.0f);
  if (addr != VertexComponentFormat::NotPresent)
  {
    // Normal
    ExpectOut(1 / 32.f);
    ExpectOut(2 / 32.f);
    ExpectOut(3 / 32.f);
    if (elements == NormalComponentCount::NTB)
    {
      // Tangent
      ExpectOut(4 / 32.f);
      ExpectOut(5 / 32.f);
      ExpectOut(6 / 32.f);
      // Binormal
      ExpectOut(7 / 32.f);
      ExpectOut(8 / 32.f);
      ExpectOut(9 / 32.f);
    }
  }

  // Second vertex, position
  ExpectOut(6.0f);
  ExpectOut(12.0f);
  if (addr != VertexComponentFormat::NotPresent)
  {
    // Normal
    ExpectOut(10 / 32.f);
    ExpectOut(11 / 32.f);
    ExpectOut(12 / 32.f);
    EXPECT_EQ(VertexLoaderManager::normal_cache[0], 10 / 32.f);
    EXPECT_EQ(VertexLoaderManager::normal_cache[1], 11 / 32.f);
    EXPECT_EQ(VertexLoaderManager::normal_cache[2], 12 / 32.f);
    if (elements == NormalComponentCount::NTB)
    {
      // Tangent
      ExpectOut(13 / 32.f);
      ExpectOut(14 / 32.f);
      ExpectOut(15 / 32.f);
      // Binormal
      ExpectOut(16 / 32.f);
      ExpectOut(17 / 32.f);
      ExpectOut(18 / 32.f);

      EXPECT_EQ(VertexLoaderManager::tangent_cache[0], 13 / 32.f);
      EXPECT_EQ(VertexLoaderManager::tangent_cache[1], 14 / 32.f);
      EXPECT_EQ(VertexLoaderManager::tangent_cache[2], 15 / 32.f);
      // Last index is padding/junk
      EXPECT_EQ(VertexLoaderManager::binormal_cache[0], 16 / 32.f);
      EXPECT_EQ(VertexLoaderManager::binormal_cache[1], 17 / 32.f);
      EXPECT_EQ(VertexLoaderManager::binormal_cache[2], 18 / 32.f);
    }
  }

  if (addr == VertexComponentFormat::NotPresent)
  {
    // Expect these to not be written
    EXPECT_EQ(VertexLoaderManager::normal_cache[0], -42.f);
    EXPECT_EQ(VertexLoaderManager::normal_cache[1], -43.f);
    EXPECT_EQ(VertexLoaderManager::normal_cache[2], -44.f);
    EXPECT_EQ(VertexLoaderManager::normal_cache[3], -45.f);
  }
  if (addr == VertexComponentFormat::NotPresent || elements == NormalComponentCount::N)
  {
    // Expect these to not be written
    EXPECT_EQ(VertexLoaderManager::binormal_cache[0], 42.f);
    EXPECT_EQ(VertexLoaderManager::binormal_cache[1], 43.f);
    EXPECT_EQ(VertexLoaderManager::binormal_cache[2], 44.f);
    EXPECT_EQ(VertexLoaderManager::binormal_cache[3], 45.f);
    EXPECT_EQ(VertexLoaderManager::tangent_cache[0], 46.f);
    EXPECT_EQ(VertexLoaderManager::tangent_cache[1], 47.f);
    EXPECT_EQ(VertexLoaderManager::tangent_cache[2], 48.f);
    EXPECT_EQ(VertexLoaderManager::tangent_cache[3], 49.f);
  }
}

class VertexLoaderSkippedColorsTest : public VertexLoaderTest,
                                      public ::testing::WithParamInterface<std::tuple<bool, bool>>
{
};
INSTANTIATE_TEST_SUITE_P(AllCombinations, VertexLoaderSkippedColorsTest,
                         ::testing::Combine(::testing::Values(false, true),
                                            ::testing::Values(false, true)));

TEST_P(VertexLoaderSkippedColorsTest, SkippedColors)
{
  auto [enable_color_0, enable_color_1] = GetParam();

  size_t input_size = 1;
  size_t output_size = 3 * sizeof(float);
  size_t color_0_offset = 0;
  size_t color_1_offset = 0;

  m_vtx_desc.low.Position = VertexComponentFormat::Index8;
  if (enable_color_0)
  {
    m_vtx_desc.low.Color0 = VertexComponentFormat::Index8;
    input_size++;
    color_0_offset = output_size;
    output_size += sizeof(u32);
  }
  if (enable_color_1)
  {
    m_vtx_desc.low.Color1 = VertexComponentFormat::Index8;
    input_size++;
    color_1_offset = output_size;
    output_size += sizeof(u32);
  }

  m_vtx_attr.g0.PosElements = CoordComponentCount::XYZ;
  m_vtx_attr.g0.PosFormat = ComponentFormat::Float;
  m_vtx_attr.g0.Color0Elements = ColorComponentCount::RGBA;
  m_vtx_attr.g0.Color0Comp = ColorFormat::RGBA8888;
  m_vtx_attr.g0.Color1Elements = ColorComponentCount::RGBA;
  m_vtx_attr.g0.Color1Comp = ColorFormat::RGBA8888;

  CreateAndCheckSizes(input_size, output_size);

  // Vertex 0
  Input<u8>(1);
  if (enable_color_0)
    Input<u8>(1);
  if (enable_color_1)
    Input<u8>(1);
  // Vertex 1
  Input<u8>(0);
  if (enable_color_0)
    Input<u8>(0);
  if (enable_color_1)
    Input<u8>(0);
  // Position array
  VertexLoaderManager::cached_arraybases[CPArray::Position] = m_src.GetPointer();
  g_main_cp_state.array_strides[CPArray::Position] =
      sizeof(float);  // so 1, 2, 3 for index 0; 2, 3, 4 for index 1
  Input(1.f);
  Input(2.f);
  Input(3.f);
  Input(4.f);
  // Color array 0
  VertexLoaderManager::cached_arraybases[CPArray::Color0] = m_src.GetPointer();
  g_main_cp_state.array_strides[CPArray::Color0] = sizeof(u32);
  Input<u32>(0x00010203u);
  Input<u32>(0x04050607u);
  // Color array 1
  VertexLoaderManager::cached_arraybases[CPArray::Color1] = m_src.GetPointer();
  g_main_cp_state.array_strides[CPArray::Color1] = sizeof(u32);
  Input<u32>(0x08090a0bu);
  Input<u32>(0x0c0d0e0fu);

  ASSERT_EQ(m_loader->m_native_vtx_decl.colors[0].enable, enable_color_0);
  if (enable_color_0)
  {
    ASSERT_EQ(m_loader->m_native_vtx_decl.colors[0].offset, color_0_offset);
  }
  ASSERT_EQ(m_loader->m_native_vtx_decl.colors[1].enable, enable_color_1);
  if (enable_color_1)
  {
    ASSERT_EQ(m_loader->m_native_vtx_decl.colors[1].offset, color_1_offset);
  }

  RunVertices(2);
  // Vertex 0
  ExpectOut(2);
  ExpectOut(3);
  ExpectOut(4);
  if (enable_color_0)
  {
    EXPECT_EQ((m_dst.Read<u32, true>()), 0x04050607u);
  }
  if (enable_color_1)
  {
    EXPECT_EQ((m_dst.Read<u32, true>()), 0x0c0d0e0fu);
  }
  // Vertex 1
  ExpectOut(1);
  ExpectOut(2);
  ExpectOut(3);
  if (enable_color_0)
  {
    EXPECT_EQ((m_dst.Read<u32, true>()), 0x00010203u);
  }
  if (enable_color_1)
  {
    EXPECT_EQ((m_dst.Read<u32, true>()), 0x08090a0bu);
  }
}

class VertexLoaderSkippedTexCoordsTest : public VertexLoaderTest,
                                         public ::testing::WithParamInterface<u32>
{
public:
  static constexpr u32 NUM_COMPONENTS_TO_TEST = 3;
  static constexpr u32 NUM_PARAMETERS_PER_COMPONENT = 3;
  static constexpr u32 NUM_COMBINATIONS =
      1 << (NUM_COMPONENTS_TO_TEST * NUM_PARAMETERS_PER_COMPONENT);
};
INSTANTIATE_TEST_SUITE_P(AllCombinations, VertexLoaderSkippedTexCoordsTest,
                         ::testing::Range(0u, VertexLoaderSkippedTexCoordsTest::NUM_COMBINATIONS));

TEST_P(VertexLoaderSkippedTexCoordsTest, SkippedTextures)
{
  std::array<bool, NUM_COMPONENTS_TO_TEST> enable_tex, enable_matrix, use_st;
  const u32 param = GetParam();
  for (u32 component = 0; component < NUM_COMPONENTS_TO_TEST; component++)
  {
    const u32 bits = param >> (component * NUM_PARAMETERS_PER_COMPONENT);
    enable_tex[component] = (bits & 1);
    enable_matrix[component] = (bits & 2);
    use_st[component] = (bits & 4);
  }

  size_t input_size = 1;
  size_t output_size = 3 * sizeof(float);

  std::array<bool, NUM_COMPONENTS_TO_TEST> component_enabled{};
  std::array<size_t, NUM_COMPONENTS_TO_TEST> component_offset{};

  m_vtx_desc.low.Position = VertexComponentFormat::Index8;
  m_vtx_attr.g0.PosElements = CoordComponentCount::XYZ;
  m_vtx_attr.g0.PosFormat = ComponentFormat::Float;

  for (size_t i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    if (enable_matrix[i] || enable_tex[i])
    {
      component_enabled[i] = true;
      component_offset[i] = output_size;
      if (enable_matrix[i])
      {
        output_size += 3 * sizeof(float);
      }
      else
      {
        if (use_st[i])
        {
          output_size += 2 * sizeof(float);
        }
        else
        {
          output_size += sizeof(float);
        }
      }
    }
    if (enable_matrix[i])
    {
      m_vtx_desc.low.TexMatIdx[i] = enable_matrix[i];
      input_size++;
    }
    if (enable_tex[i])
    {
      m_vtx_desc.high.TexCoord[i] = VertexComponentFormat::Index8;
      input_size++;
    }

    m_vtx_attr.SetTexElements(i, use_st[i] ? TexComponentCount::ST : TexComponentCount::S);
    m_vtx_attr.SetTexFormat(i, ComponentFormat::Float);
    m_vtx_attr.SetTexFrac(i, 0);
  }

  CreateAndCheckSizes(input_size, output_size);

  // Vertex 0
  for (size_t i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    if (enable_matrix[i])
      Input<u8>(u8(20 + i));
  }
  Input<u8>(1);  // Position
  for (size_t i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    if (enable_tex[i])
      Input<u8>(1);
  }
  // Vertex 1
  for (size_t i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    if (enable_matrix[i])
      Input<u8>(u8(10 + i));
  }
  Input<u8>(0);  // Position
  for (size_t i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    if (enable_tex[i])
      Input<u8>(0);
  }
  // Position array
  VertexLoaderManager::cached_arraybases[CPArray::Position] = m_src.GetPointer();
  g_main_cp_state.array_strides[CPArray::Position] =
      sizeof(float);  // so 1, 2, 3 for index 0; 2, 3, 4 for index 1
  Input(1.f);
  Input(2.f);
  Input(3.f);
  Input(4.f);
  // Texture coord arrays
  for (u8 i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    VertexLoaderManager::cached_arraybases[CPArray::TexCoord0 + i] = m_src.GetPointer();
    g_main_cp_state.array_strides[CPArray::TexCoord0 + i] = 2 * sizeof(float);
    Input<float>(i * 100 + 11);
    Input<float>(i * 100 + 12);
    Input<float>(i * 100 + 21);
    Input<float>(i * 100 + 22);
  }

  for (size_t i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[i].enable, component_enabled[i]);
    if (component_enabled[i])
    {
      ASSERT_EQ(m_loader->m_native_vtx_decl.texcoords[i].offset, component_offset[i]);
    }
  }

  RunVertices(2);

  // Vertex 0
  ExpectOut(2);
  ExpectOut(3);
  ExpectOut(4);
  for (size_t i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    size_t num_read = 0;
    if (enable_tex[i])
    {
      ExpectOut(i * 100 + 21);
      num_read++;
      if (use_st[i])
      {
        ExpectOut(i * 100 + 22);
        num_read++;
      }
    }
    if (enable_matrix[i])
    {
      // With a matrix there are always 3 components; otherwise-unused components should be 0
      while (num_read++ < 2)
        ExpectOut(0);
      ExpectOut(20 + i);
    }
  }
  // Vertex 1
  ExpectOut(1);
  ExpectOut(2);
  ExpectOut(3);
  for (size_t i = 0; i < NUM_COMPONENTS_TO_TEST; i++)
  {
    size_t num_read = 0;
    if (enable_tex[i])
    {
      ExpectOut(i * 100 + 11);
      num_read++;
      if (use_st[i])
      {
        ExpectOut(i * 100 + 12);
        num_read++;
      }
    }
    if (enable_matrix[i])
    {
      // With a matrix there are always 3 components; otherwise-unused components should be 0
      while (num_read++ < 2)
        ExpectOut(0);
      ExpectOut(10 + i);
    }
  }
}

// For gtest, which doesn't know about our fmt::formatters by default
static void PrintTo(const VertexComponentFormat& t, std::ostream* os)
{
  *os << fmt::to_string(t);
}
static void PrintTo(const ComponentFormat& t, std::ostream* os)
{
  *os << fmt::to_string(t);
}
static void PrintTo(const CoordComponentCount& t, std::ostream* os)
{
  *os << fmt::to_string(t);
}
static void PrintTo(const NormalComponentCount& t, std::ostream* os)
{
  *os << fmt::to_string(t);
}

#ifdef _M_ARM_64
// VertexLoaderColumns against the software loader: what the two write, how many vertices they load
// and what they leave for zfreeze, to the bit.
class VertexLoaderColumnsTest : public testing::Test
{
protected:
  // Bytes that end where memory does: one read or written past them faults
  class Edge
  {
  public:
    Edge()
    {
      m_page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
      m_begin = static_cast<u8*>(
          mmap(nullptr, SIZE + m_page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
      if (m_begin == MAP_FAILED || mprotect(m_begin + SIZE, m_page, PROT_NONE))
        std::abort();
    }
    ~Edge() { munmap(m_begin, SIZE + m_page); }
    Edge(const Edge&) = delete;
    Edge& operator=(const Edge&) = delete;
    u8* Begin() const { return m_begin; }
    u8* End() const { return m_begin + SIZE; }
    static constexpr size_t SIZE = 1 << 20;

  private:
    size_t m_page;
    u8* m_begin;
  };

  u32 Below(u32 n) { return static_cast<u32>(m_random() % n); }

  // Any bytes, and among them NaNs, quiet and signaling, denormals, infinities and zeros
  void Fill(const Edge& edge)
  {
    constexpr std::array<u32, 10> ODD = {0x7fc00000, 0xffc12345, 0x7f800001, 0xffa00000,
                                         0x00000001, 0x807fffff, 0x7f800000, 0xff800000,
                                         0x00000000, 0x80000000};
    for (u8* at = edge.Begin(); at < edge.End(); at += 4)
    {
      const u32 word = Common::swap32(Below(4) ? static_cast<u32>(m_random()) :
                                                 ODD[Below(static_cast<u32>(ODD.size()))]);
      std::memcpy(at, &word, 4);
    }
  }

  static auto Zfreeze()
  {
    return std::tie(VertexLoaderManager::position_matrix_index_cache,
                    VertexLoaderManager::position_cache, VertexLoaderManager::normal_cache,
                    VertexLoaderManager::tangent_cache, VertexLoaderManager::binormal_cache);
  }

  struct Left
  {
    int count;
    std::vector<u8> written;
    std::vector<u32> caches;
    bool operator==(const Left&) const = default;
  };

  Left Run(VertexLoaderBase& loader, const u8* src, int count)
  {
    // what no loader writes, so that what is not written shows
    std::apply([](auto&... cache) { (std::memset(cache.data(), 0xAB, sizeof(cache)), ...); },
               Zfreeze());
    const size_t size = static_cast<size_t>(count) * loader.m_native_vtx_decl.stride;
    u8* const dst = m_out.End() - size;
    std::memset(dst - 64, 0xCD, size + 64);
    Left left{};
    left.count = loader.RunVertices(src, dst, count);
    // (past the last it kept, the software loader leaves what it wrote of a skipped vertex)
    left.written.assign(dst - 64, dst + left.count * loader.m_native_vtx_decl.stride);
    std::apply(
        [&](const auto&... cache) {
          const auto add = [&](const auto& c) {
            const u32* const words = reinterpret_cast<const u32*>(c.data());
            left.caches.insert(left.caches.end(), words, words + sizeof(c) / 4);
          };
          (add(cache), ...);
        },
        Zfreeze());
    return left;
  }

  // False, saying what of, where they part
  bool Same(const TVtxDesc& desc, const VAT& vat, const u8* src, int count)
  {
    VertexLoaderColumns columns(desc, vat);
    VertexLoader software(desc, vat);
    const Left ours = Run(columns, src, count), want = Run(software, src, count);
    m_skipped += want.count != count;
    if (ours == want)
      return true;
    ADD_FAILURE() << fmt::format("{:08x} {:08x}, {:08x} {:08x} {:08x}, {} vertices ({}, {})",
                                 desc.low.Hex, desc.high.Hex, vat.g0.Hex, vat.g1.Hex, vat.g2.Hex,
                                 count, ours.count, want.count);
    return false;
  }

  std::mt19937 m_random{1};
  std::array<u8, 256> m_index_bytes{};  // by place in the vertex: 1 an index's high byte, 2 its low
  u32 m_past = 0;                       // bytes that a direct color is read past its end
  Edge m_arrays, m_vertices, m_out;
  u32 m_skipped = 0;
};

// Each way to load one attribute, alone beside a position: every index, type and number of
// components, every stride an array can have, from every alignment, the data and the vertices
// ending where memory does. With the guest's denormals kept and flushed.
TEST_F(VertexLoaderColumnsTest, EveryAttribute)
{
  Fill(m_arrays);
  constexpr u32 MOST_INDEX = 5;
  u32 ran = 0;
  const auto check = [&](TVtxDesc desc, VAT vat, CPArray array, u32 element) {
    for (u32 stride = 0; stride < 256; stride++)
    {
      for (u32 off = 0; off < 4; off++)
      {
        const int count = 1 + static_cast<int>((stride + off) % 5);
        const u32 size = VertexLoaderBase::GetVertexSize(desc, vat);
        u8* const src = m_vertices.End() - off - size * count - m_past;
        for (u8* at = src; at < m_vertices.End(); at++)
          *at = static_cast<u8>(m_random());
        // small indices, wherever one may be
        if (array != CPArray::XF_A)
        {
          for (u32 at = 0; at < size * count; at++)
            src[at] = m_index_bytes[at % size] == 1 ? 0 :
                      m_index_bytes[at % size] == 2 ? static_cast<u8>(Below(MOST_INDEX + 1)) :
                                                      src[at];
          g_main_cp_state.array_strides[array] = stride;
          VertexLoaderManager::cached_arraybases[array] =
              m_arrays.End() - off - MOST_INDEX * stride - element;
        }
        else if (stride)  // nothing indexed: one stride is all of them
        {
          break;
        }
        for (const u64 fpcr : {u64{0}, u64{1} << 24})  // FZ
        {
          __asm__ volatile("msr fpcr, %0" : : "r"(fpcr));
          const bool same = Same(desc, vat, src, count);
          __asm__ volatile("msr fpcr, %0" : : "r"(u64{0}));
          ran++;
          if (!same)
            return false;
        }
      }
    }
    return true;
  };
  constexpr std::array INDICES = {VertexComponentFormat::Direct, VertexComponentFormat::Index8,
                                  VertexComponentFormat::Index16};
  // Marks where the vertex holds an index: its high byte 0, its low byte small
  const auto index_at = [&](u32 at, VertexComponentFormat type) {
    if (type == VertexComponentFormat::Index16)
      m_index_bytes[at++] = 1;
    if (IsIndexed(type))
      m_index_bytes[at++] = 2;
    return at;
  };
  for (const VertexComponentFormat type : INDICES)
  {
    const auto of = [type](CPArray array) { return IsIndexed(type) ? array : CPArray::XF_A; };
    for (u32 f = 0; f < 8; f++)
    {
      const ComponentFormat format = static_cast<ComponentFormat>(f);
      const u32 bytes = GetElementSize(format);
      for (u32 elements = 0; elements < 2; elements++)
      {
        TVtxDesc desc;
        VAT vat;
        desc.low.Position = type;
        vat.g0.PosElements = static_cast<CoordComponentCount>(elements);
        vat.g0.PosFormat = format;
        vat.g0.PosFrac = Below(32);
        m_index_bytes = {};
        index_at(0, type);
        ASSERT_TRUE(check(desc, vat, of(CPArray::Position), bytes * (2 + elements)));

        desc.low.Position = VertexComponentFormat::Direct;
        vat.g0.PosFormat = ComponentFormat::Byte;
        const u32 after = 2 + elements;
        if (format <= ComponentFormat::Float)  // the software loader takes no other here
        {
          desc.high.Tex0Coord = type;
          vat.g0.Tex0CoordElements = static_cast<TexComponentCount>(elements);
          vat.g0.Tex0CoordFormat = format;
          vat.g0.Tex0Frac = static_cast<u8>(Below(32));
          m_index_bytes = {};
          index_at(after, type);
          ASSERT_TRUE(check(desc, vat, of(CPArray::TexCoord0), bytes * (1 + elements)));
        }

        desc.high.Hex = 0;
        desc.low.Normal = type;
        vat.g0.NormalElements = static_cast<NormalComponentCount>(elements);
        vat.g0.NormalFormat = format;
        for (const bool index3 : {false, true})
        {
          vat.g0.NormalIndex3 = index3;
          m_index_bytes = {};
          u32 at = after;
          for (u32 i = 0; i < (index3 && elements ? 3u : 1u); i++)
            at = index_at(at, type);
          ASSERT_TRUE(check(desc, vat, of(CPArray::Normal), bytes * (elements ? 9 : 3)));
        }
      }
    }
    for (u32 f = 0; f <= static_cast<u32>(ColorFormat::RGBA8888); f++)
    {
      TVtxDesc desc;
      VAT vat;
      desc.low.Position = VertexComponentFormat::Direct;
      vat.g0.PosFormat = ComponentFormat::Byte;
      desc.low.Color0 = type;
      vat.g0.Color0Comp = static_cast<ColorFormat>(f);
      m_index_bytes = {};
      index_at(2, type);
      const u32 size =
          VertexLoader_Color::GetSize(VertexComponentFormat::Direct, vat.g0.Color0Comp);
      // (the software loader reads four bytes of an RGB888)
      const bool past = vat.g0.Color0Comp == ColorFormat::RGB888;
      m_past = past && !IsIndexed(type);
      ASSERT_TRUE(check(desc, vat, of(CPArray::Color0), size + past));
      m_past = 0;
    }
  }
  EXPECT_GT(ran, 200000u);
}

// Each format that has a loop of its own, and those a step away from one that have none, with the
// arrays and the vertices ending where memory does, and with a vertex to skip in each place.
TEST_F(VertexLoaderColumnsTest, WholeVertices)
{
  Fill(m_arrays);
  constexpr u32 MOST_INDEX = 9;
  u32 whole = 0, formats = 0;
  for (u32 n = 0; n < 2 * 4 * 4 * 4 * 4 * 4 * 2 * 8; n++)
  {
    u32 rest = n;
    const auto pick = [&rest](u32 of) { return std::exchange(rest, rest / of) % of; };
    TVtxDesc desc;
    VAT vat;
    desc.low.PosMatIdx = pick(2) != 0;
    desc.low.Position = static_cast<VertexComponentFormat>(pick(4));
    desc.low.Normal = static_cast<VertexComponentFormat>(pick(4));
    desc.low.Color0 = static_cast<VertexComponentFormat>(pick(4));
    desc.high.Tex0Coord = static_cast<VertexComponentFormat>(pick(4));
    desc.high.Tex1Coord = static_cast<VertexComponentFormat>(pick(4));
    vat.g0.PosElements = static_cast<CoordComponentCount>(pick(2));
    vat.g0.PosFormat = vat.g0.NormalFormat = vat.g0.Tex0CoordFormat = vat.g1.Tex1CoordFormat =
        ComponentFormat::Float;
    vat.g0.Color0Comp = ColorFormat::RGBA8888;
    vat.g0.Tex0CoordElements = vat.g1.Tex1CoordElements = TexComponentCount::ST;
    vat.g0.PosFrac = vat.g0.Tex0Frac = 5;  // of no float
    switch (pick(8))
    {
    case 1:
      vat.g0.PosFormat = ComponentFormat::Short;
      break;
    case 2:
      vat.g0.NormalElements = NormalComponentCount::NTB;
      break;
    case 3:
      vat.g0.Color0Comp = ColorFormat::RGBA4444;
      break;
    case 4:
      vat.g1.Tex1CoordFormat = ComponentFormat::UByte;
      break;
    case 5:
      desc.low.Color1 = VertexComponentFormat::Index8;
      break;
    case 6:
      desc.low.Tex0MatIdx = true;
      break;
    case 7:
      vat.g0.Tex0CoordElements = TexComponentCount::S;
      break;
    }
    if (desc.low.Position == VertexComponentFormat::NotPresent)
      continue;
    formats++;
    whole += VertexLoaderColumns(desc, vat).IsWhole();

    // Small indices, by where the vertex holds them (VertexLoaderBase::GetVertexSize's order)
    std::vector<u32> low_bytes, high_bytes;
    u32 at = std::popcount(desc.low.Hex & 0x1ff);
    const u32 position = at;
    const auto place = [&](VertexComponentFormat type, u32 size) {
      if (type == VertexComponentFormat::Index16)
        high_bytes.push_back(at++);
      if (IsIndexed(type))
        low_bytes.push_back(at++);
      else if (type == VertexComponentFormat::Direct)
        at += size;
    };
    const u32 vectors = vat.g0.NormalElements == NormalComponentCount::NTB ? 9 : 3;
    place(desc.low.Position, GetElementSize(vat.g0.PosFormat) *
                                 (vat.g0.PosElements == CoordComponentCount::XY ? 2 : 3));
    place(desc.low.Normal, sizeof(float) * vectors);
    place(desc.low.Color0, vat.g0.Color0Comp == ColorFormat::RGBA8888 ? 4 : 2);
    place(desc.low.Color1, 4);
    place(desc.high.Tex0Coord, vat.g0.Tex0CoordElements == TexComponentCount::S ? 4 : 8);
    place(desc.high.Tex1Coord, 2 * GetElementSize(vat.g1.Tex1CoordFormat));
    const u32 size = VertexLoaderBase::GetVertexSize(desc, vat);
    ASSERT_EQ(at, size);

    for (const int count : {1, 2, 3, 4, 11})
    {
      for (u8 i = 0; i < 12; i++)
      {
        const CPArray array = CPArray::Position + i;
        const u32 stride = Below(256), element = i == 0 ? 12 : i == 1 ? 36 : i < 4 ? 4 : 8;
        g_main_cp_state.array_strides[array] = stride;
        VertexLoaderManager::cached_arraybases[array] =
            m_arrays.End() - MOST_INDEX * stride - element;
      }
      u8* const src = m_vertices.End() - size * count;
      for (u8* byte = src; byte < m_vertices.End(); byte++)
        *byte = static_cast<u8>(m_random());
      for (int v = 0; v < count; v++)
      {
        for (const u32 byte : high_bytes)
          src[v * size + byte] = 0;
        for (const u32 byte : low_bytes)
          src[v * size + byte] = static_cast<u8>(Below(MOST_INDEX + 1));
      }
      ASSERT_TRUE(Same(desc, vat, src, count));
      if (!IsIndexed(desc.low.Position))
        continue;
      // (the software loader reads the array at the index of a vertex it skips)
      g_main_cp_state.array_strides[CPArray::Position] = 0;
      const u32 bytes = desc.low.Position == VertexComponentFormat::Index16 ? 2 : 1;
      std::memset(src + Below(count) * size + position, 0xff, bytes);
      ASSERT_TRUE(Same(desc, vat, src, count));
    }
  }
  // 2 matrices by 2 positions by: indexed, 2 by 3 normals by 3 colors by 5 pairs of coordinates;
  // direct, 2 by 2 by 3. Of each eight a format is made in, those whose step is of something it has
  // not are the same format again.
  EXPECT_GE(whole, 2u * 2 * (2 * 3 * 3 * 5 + 2 * 2 * 3));
  EXPECT_LT(whole, formats);
  EXPECT_GT(m_skipped, 1000u);
}

// Any formats, all attributes and texture matrices among them, vertices to skip among them.
TEST_F(VertexLoaderColumnsTest, AnyFormat)
{
  Fill(m_arrays);
  Fill(m_vertices);
  for (u32 n = 0; n < 30000; n++)
  {
    TVtxDesc desc;
    VAT vat;
    desc.low.Hex = m_random() & 0x1ffff;
    desc.high.Hex = m_random() & 0xffff;
    if (Below(3))  // as games have them: few texture coordinates, no texture matrices
    {
      desc.low.Hex &= ~0x1feu;
      desc.high.Hex &= 0xf;
    }
    if (desc.low.Position == VertexComponentFormat::NotPresent)
      desc.low.Position = VertexComponentFormat::Index16;
    vat.g0.Hex = static_cast<u32>(m_random());
    vat.g1.Hex = static_cast<u32>(m_random());
    vat.g2.Hex = static_cast<u32>(m_random());
    if (vat.g0.Color0Comp > ColorFormat::RGBA8888)
      vat.g0.Color0Comp = ColorFormat::RGB565;
    if (vat.g0.Color1Comp > ColorFormat::RGBA8888)
      vat.g0.Color1Comp = ColorFormat::RGBA6666;
    // nor a texture coordinate's format past Float
    const auto valid = [](u32* hex, u32 at) {
      if ((*hex >> at & 7) > static_cast<u32>(ComponentFormat::Float))
        *hex &= ~(4u << at);
    };
    valid(&vat.g0.Hex, 22);
    for (const u32 at : {1, 10, 19, 28})
      valid(&vat.g1.Hex, at);
    for (const u32 at : {6, 15, 24})
      valid(&vat.g2.Hex, at);
    // any 16-bit index stays inside: 65,535 * 15 bytes and one element
    for (u8 i = 0; i < 12; i++)
    {
      const CPArray array = CPArray::Position + i;
      VertexLoaderManager::cached_arraybases[array] = m_arrays.Begin() + Below(4096);
      g_main_cp_state.array_strides[array] = Below(16);
    }
    const int count = 1 + static_cast<int>(Below(40));
    ASSERT_TRUE(Same(desc, vat, m_vertices.Begin() + Below(Edge::SIZE / 2), count));
  }
  EXPECT_GT(m_skipped, 100u);
}
#endif
