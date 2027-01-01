#include "src/tokenizer/sampler.h"
#include "src/core/fast_exp.h"
#include <algorithm>
#include <cmath>

namespace moksha {

namespace {

void partial_sort_desc(CandToken* arr, uint32_t n, uint32_t k) noexcept {
    if (k > n) k = n;
    // Fast hybrid selection / shell sort for candidate set (no std::sort exceptions/allocs)
    if (k < n && k <= 128) {
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t max_j = i;
            for (uint32_t j = i + 1; j < n; ++j) {
                if (arr[j].val > arr[max_j].val ||
                    (arr[j].val == arr[max_j].val && arr[j].id < arr[max_j].id)) {
                    max_j = j;
                }
            }
            if (max_j != i) {
                const CandToken tmp = arr[i];
                arr[i]              = arr[max_j];
                arr[max_j]          = tmp;
            }
        }
        return;
    }

    for (uint32_t gap = n / 2; gap > 0; gap /= 2) {
        for (uint32_t i = gap; i < n; ++i) {
            const CandToken temp = arr[i];
            uint32_t j = i;
            while (j >= gap && (temp.val > arr[j - gap].val ||
                                (temp.val == arr[j - gap].val && temp.id < arr[j - gap].id))) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = temp;
        }
    }
}

// "a is weaker than b": lower logit, or equal logit and HIGHER id (canonical
// lowest-id tie break - identical ordering rule the selection sort uses).
inline bool cand_worse(const CandToken& a, const CandToken& b) noexcept {
    return (a.val < b.val) || (a.val == b.val && a.id > b.id);
}

// Bounded min-heap top-k selection (SHERLOCK-samp): keeps the k strongest
// candidates in a heap whose root is the WEAKEST member of the current top-k,
// then extracts root-first (weakest of the k first) into arr[k-1..0], which
// leaves arr[0..k) sorted val-desc / id-asc - byte-identical ordering to
// partial_sort_desc's selection sort, so sampling sequences are unchanged.
// Cost: ~n compares for the scan (vs k*n for selection at k=40), which is the
// whole sample cost at a Qwen-class 152K vocab (measured 4030us -> see
// test_component_perf).
void topk_heap_select(CandToken* arr, uint32_t n, uint32_t k) noexcept {
    if (k > n) k = n;
    if (k == 0) return;
    if (k >= n) {
        partial_sort_desc(arr, n, n);
        return;
    }

    CandToken* h = arr; // heap occupies arr[0..k), extraction reuses it
    for (uint32_t i = 0; i < k; ++i) h[i] = arr[i];

    const auto sift_down = [h](uint32_t i, uint32_t m) {
        for (;;) {
            const uint32_t l = 2 * i + 1;
            const uint32_t r = l + 1;
            uint32_t       s = i; // s = weakest of the trio
            if (l < m && cand_worse(h[l], h[s])) s = l;
            if (r < m && cand_worse(h[r], h[s])) s = r;
            if (s == i) break;
            const CandToken tmp = h[i];
            h[i]                = h[s];
            h[s]                = tmp;
            i                   = s;
        }
    };

    for (uint32_t i = k / 2; i-- > 0;) sift_down(i, k);

    for (uint32_t i = k; i < n; ++i) {
        // Replace the root when the newcomer beats the weakest kept member.
        if (cand_worse(h[0], arr[i])) {
            h[0] = arr[i];
            sift_down(0, k);
        }
    }

    // Extract root-first into the tail: position k-1 gets the k-th strongest.
    for (uint32_t j = k; j-- > 1;) {
        const CandToken top = h[0];
        h[0]                = h[j];
        h[j]                = top;
        sift_down(0, j);
    }
    // j==0: the last root is already the strongest; it sits at arr[0].
}

} // namespace

int32_t sample_logits(const float* logits, uint32_t n_vocab, const moksha_sample_params_t& sp,
                      SplitMix64& rng, const int32_t* recent_tokens, uint32_t n_recent,
                      CandToken* cands) noexcept {
    if (n_vocab == 0) return 0;

    const bool has_rep = (sp.repeat_penalty > 0.0f && std::fabs(sp.repeat_penalty - 1.0f) > 1e-6f &&
                          recent_tokens != nullptr && n_recent > 0);
    if (sp.temperature <= 0.0f && !has_rep) {
        return sample_greedy_argmax(logits, n_vocab);
    }

    for (uint32_t i = 0; i < n_vocab; ++i) {
        cands[i].id  = static_cast<int32_t>(i);
        cands[i].val = logits[i];
    }

    if (has_rep) {
        for (uint32_t r = 0; r < n_recent; ++r) {
            const int32_t tid = recent_tokens[r];
            if (tid >= 0 && static_cast<uint32_t>(tid) < n_vocab) {
                float v = logits[tid]; // Idempotent penalty relative to raw logit
                cands[tid].val = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            }
        }
    }

    if (sp.temperature <= 0.0f) {
        int32_t best_id = cands[0].id;
        float best_val  = cands[0].val;
        for (uint32_t i = 1; i < n_vocab; ++i) {
            if (cands[i].val > best_val) {
                best_val = cands[i].val;
                best_id  = cands[i].id;
            }
        }
        return best_id;
    }

    uint32_t active = n_vocab;
    if (sp.top_k > 0 && sp.top_k < active) {
        topk_heap_select(cands, active, sp.top_k);
        active = sp.top_k;
    } else {
        partial_sort_desc(cands, active, active);
    }

    const float inv_temp = 1.0f / sp.temperature;
    const float max_l    = cands[0].val * inv_temp;
    float sum_p          = 0.0f;
    for (uint32_t i = 0; i < active; ++i) {
        const float p = fast_expf(cands[i].val * inv_temp - max_l);
        cands[i].val  = p;
        sum_p += p;
    }
    const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
    for (uint32_t i = 0; i < active; ++i) cands[i].val *= inv_sum;

    // min_p filter
    if (sp.min_p > 0.0f && active > 1) {
        const float thresh = cands[0].val * sp.min_p;
        uint32_t kept = 1;
        while (kept < active && cands[kept].val >= thresh) kept++;
        active = kept;
    }

    // top_p nucleus filter
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && active > 1) {
        float cum = 0.0f;
        uint32_t kept = 0;
        while (kept < active) {
            cum += cands[kept++].val;
            if (cum >= sp.top_p) break;
        }
        active = kept;
    }

    // XTC (Exclude Top Choices) anti-slop filter
    if (sp.xtc_probability > 0.0f && active > 1 && rng.next_f32_01() < sp.xtc_probability) {
        uint32_t above = 0;
        while (above < active && cands[above].val >= sp.xtc_threshold) above++;
        if (above >= 2) {
            const uint32_t drop = above - 1; // Keep lowest candidate >= threshold
            for (uint32_t i = drop; i < active; ++i) {
                cands[i - drop] = cands[i];
            }
            active -= drop;
        }
    }

    float renorm = 0.0f;
    for (uint32_t i = 0; i < active; ++i) renorm += cands[i].val;
    float draw = rng.next_f32_01() * renorm;
    for (uint32_t i = 0; i < active; ++i) {
        draw -= cands[i].val;
        if (draw <= 0.0f) return cands[i].id;
    }
    return cands[active - 1].id;
}

} // namespace moksha
