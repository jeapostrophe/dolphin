// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "Common/CommonTypes.h"

namespace Common::FPU
{
enum RoundMode : u32
{
  ROUND_NEAR = 0,
  ROUND_CHOP = 1,
  ROUND_UP = 2,
  ROUND_DOWN = 3
};

void SetSIMDMode(RoundMode rounding_mode, bool non_ieee_mode);

/*
 * There are two different flavors of float to int conversion:
 * _mm_cvtps_epi32() and _mm_cvttps_epi32().
 *
 * The first rounds according to the MXCSR rounding bits.
 * The second one always uses round towards zero.
 */
void SaveSIMDState();
void LoadSIMDState();
void LoadDefaultSIMDState();

// The calling thread's SIMD state as it stands, put back when this goes out of scope: for a
// caller on whose own thread guest code runs (a libretro frontend, with the CPU on its thread),
// so the guest's rounding and non-IEEE modes end with the call. Its own value, not
// SaveSIMDState's one slot, which Fifo uses inside a frame.
class ScopedSIMDState
{
public:
  ScopedSIMDState();
  ~ScopedSIMDState();
  ScopedSIMDState(const ScopedSIMDState&) = delete;
  ScopedSIMDState& operator=(const ScopedSIMDState&) = delete;

private:
  u64 m_state;
};
}  // namespace Common::FPU
