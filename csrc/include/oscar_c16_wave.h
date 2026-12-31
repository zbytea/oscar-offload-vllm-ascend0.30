// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#ifndef OSCAR_SCHEDULE_FN
#define OSCAR_SCHEDULE_FN inline
#define OSCAR_WAVE_LOCAL_MACRO
#endif

namespace oscar_ascend_schedule {
// Source 0 ownership only. The first pass still admits a whole 16-member
// cluster or none. Splitting the last wave changes only the second pass.
// All inputs are uniform kernel arguments, including the padded token count.
struct C16Wave {
  int64_t whole;
  int64_t parts;

  OSCAR_SCHEDULE_FN int64_t Items(int64_t buckets) const {
    return whole + (buckets - whole) * parts;
  }
  OSCAR_SCHEDULE_FN int64_t Bucket(int64_t item) const {
    return item < whole ? item : whole + (item - whole) / parts;
  }
  OSCAR_SCHEDULE_FN int32_t Size(int64_t item) const {
    return item < whole ? 16 : static_cast<int32_t>(16 / parts);
  }
  OSCAR_SCHEDULE_FN int32_t First(int64_t item) const {
    return item < whole ? 0 : static_cast<int32_t>((item - whole) % parts) * Size(item);
  }
};

// A 4-member unit is the smallest legal round for the score/P flag ring.
// Never add a wave just to split a cluster. For multiple head/split
// segments keep original segment strides and original bucket ownership.
OSCAR_SCHEDULE_FN C16Wave PlanC16Wave(int64_t buckets, int64_t cores,
    int64_t tokens, int64_t hq, int64_t segments) {
  if (segments != 1 || hq != 6 || tokens < 8192 || cores <= 1 || buckets < cores)
    return C16Wave{buckets, 1};
  const int64_t tail = buckets % cores;
  if (!tail || tail * 2 > cores) return C16Wave{buckets, 1};
  return C16Wave{buckets - tail, tail * 4 <= cores ? 4 : 2};
}
}  // namespace oscar_ascend_schedule
#ifdef OSCAR_WAVE_LOCAL_MACRO
#undef OSCAR_SCHEDULE_FN
#undef OSCAR_WAVE_LOCAL_MACRO
#endif
