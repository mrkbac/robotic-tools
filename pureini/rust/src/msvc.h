// What Cloudini expects from GCC and Clang, for MSVC.

#pragma once

#define __attribute__(attributes)

#ifdef _M_X64
// Always there, but MSVC does not say so.
#define __SSE__ 1
#define __SSE4_1__ 1
#endif
