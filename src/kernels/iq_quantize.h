#pragma once
#include <cstddef>
#include <cstdint>
namespace moksha {
void quantize_row_iq2_xxs_ref(const float* src, void* dst, size_t n);
void quantize_row_iq2_xs_ref(const float* src, void* dst, size_t n);
}
