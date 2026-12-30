// What stands behind libculkan.so in these tests, where the C library usually is.
#pragma once

#include "platform/platform.h"

// From now on, this stand-in answers everything that this process asks of NVIDIA's kernel driver. As long as
// there is none, it looks as if the machine had no such driver. So these tests never open a real device file.
//
// The files of the stand-in need other numbers than the real ones, which are between these two. In the
// recordings they are lower, and those that Culkan opens are higher (see tests/recording.h).
constexpr int kFirstRealFile = 100;
constexpr int kLastRealFile  = 999;
[[gnu::visibility("default")]] void put_behind_culkan(culkan::Platform *driver);
