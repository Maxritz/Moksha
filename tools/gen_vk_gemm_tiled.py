#!/usr/bin/env python3
"""Clean-room SPIR-V 1.3 assembler for the tiled GEMM candidate (Moksha).

Emits src/kernels/vulkan/vk_spirv_gemm_tiled.h (constexpr uint32_t array) and
a temporary .spv for offline spirv-val. No SDK tools in the build path; this
script is run manually and its output is committed.

Shader contract (identical interface to kMokshaSpirvUmaGemm):
  Y[tok * M + m] = sum_k W[m * K + k] * X[tok * K + k]
  LocalSize 64x1x1; push constants {M, N, K}; bindings 0=W, 1=X, 2=Y (f32).

Tiling: one invocation computes 4 W-rows for 1 token.
  gid -> tok = gid / (M/4), row_block = gid % (M/4)
  rows are clamped (UMin) for LOAD safety; stores guarded per row.
  X is loaded once per 4 rows (traffic /4) and each row keeps an independent
  FMA chain (ILP) -- the baseline's single serial chain was the bottleneck.
"""
import struct, sys

class Asm:
    def __init__(self):
        self.w = [0x07230203, 0x00010300, 0x00000000, 0, 0]  # bound patched later
        self.next_id = 1
    def id(self):
        i = self.next_id; self.next_id += 1; return i
    def op(self, opcode, *operands):
        # operands: ints (IDs/literals) or bytes (literal string, padded)
        start = len(self.w)
        self.w.append(0)  # placeholder for (wc<<16)|op
        n = 1
        for o in operands:
            if isinstance(o, bytes):
                # SPIR-V literal strings are NUL-terminated and padded to a
                # 4-byte multiple. "GLSL.std.450" is exactly 12 bytes, so a
                # pure pad-to-multiple appends no NUL and the validator reads
                # into the next word ('GLSL.std.4506' -> invalid import).
                pad = ((-len(o) - 1) % 4) + 1
                b = o + b'\0' * pad
                for j in range(0, len(b), 4):
                    self.w.append(struct.unpack('<I', b[j:j+4])[0]); n += 1
            else:
                self.w.append(o & 0xFFFFFFFF); n += 1
        self.w[start] = (n << 16) | opcode
        return n
    def finish(self, bound_cap=256):
        self.w[3] = max(self.next_id, 1)  # Bound = next unused id (spec-correct)
        return self.w

a = Asm()

# ---- IDs: types -----------------------------------------------------------
t_void  = a.id()   # OpTypeVoid
t_fn    = a.id()   # OpTypeFunction void
t_uint  = a.id()   # OpTypeInt 32 0
t_float = a.id()   # OpTypeFloat 32
t_v3uint= a.id()   # uvec3
p_in_v3 = a.id()   # ptr Input uvec3
var_gid = a.id()   # builtin GlobalInvocationId

t_ra_f  = a.id()   # runtimearray float
t_st_f  = a.id()   # struct { ra_f }
p_sb_st = a.id()   # ptr StorageBuffer struct
p_sb_f  = a.id()   # ptr StorageBuffer float
var_w   = a.id(); var_x = a.id(); var_y = a.id()

t_pc    = a.id()   # struct {u32,u32,u32}
p_pc_st = a.id()   # ptr PushConstant struct
p_pc_u  = a.id()   # ptr PushConstant uint
var_pc  = a.id()

t_bool  = a.id()
p_in_u  = a.id()   # ptr Input uint
c_u0    = a.id(); c_u1 = a.id(); c_u2 = a.id(); c_u3 = a.id(); c_u4 = a.id()
c_f0    = a.id()
t_f4    = a.id()   # unused in v1? reserved
fn_main = a.id()   # function id
set_g   = a.id()   # ext import GLSL.std.450

# ---- header + capabilities -------------------------------------------------
a.op(17, 1)                       # OpCapability Shader
# Layout: ExtInstImport comes after capabilities and BEFORE OpMemoryModel.
a.op(11, set_g, b'GLSL.std.450')  # OpExtInstImport
a.op(14, 0, 1)                     # OpMemoryModel Logical GLSL450 (opcode 14; 3 is OpSource)
# OpEntryPoint GLCompute %fn "main" %var_gid
a.op(15, 5, fn_main, b'main', var_gid)
# OpExecutionMode %fn LocalSize 64 1 1
a.op(16, fn_main, 17, 64, 1, 1)
# OpSource (optional, skip)

# ---- decorations ------------------------------------------------------------
a.op(71, var_gid, 11, 28)         # BuiltIn GlobalInvocationId
a.op(71, t_ra_f, 6, 4)            # ArrayStride 4
a.op(71, t_st_f, 2)               # Block
a.op(72, t_st_f, 0, 35, 0)        # member 0 Offset 0
for var, binding in ((var_w, 0), (var_x, 1), (var_y, 2)):
    a.op(71, var, 34, 0)          # DescriptorSet 0
    a.op(71, var, 33, binding)    # Binding
a.op(71, t_pc, 2)                 # Block
a.op(72, t_pc, 0, 35, 0)
a.op(72, t_pc, 1, 35, 4)
a.op(72, t_pc, 2, 35, 8)

# ---- types / globals ---------------------------------------------------------
a.op(19, t_void)                          # OpTypeVoid
a.op(33, t_fn, t_void)                    # OpTypeFunction
a.op(21, t_uint, 32, 0)                   # OpTypeInt
a.op(22, t_float, 32)                     # OpTypeFloat
a.op(23, t_v3uint, t_uint, 3)             # OpTypeVector
a.op(32, p_in_v3, 1, t_v3uint)            # OpTypePointer Input
a.op(59, p_in_v3, var_gid, 1)             # OpVariable Input
a.op(29, t_ra_f, t_float)                 # OpTypeRuntimeArray
a.op(30, t_st_f, t_ra_f)                  # OpTypeStruct
a.op(32, p_sb_st, 12, t_st_f)             # ptr SB struct (SC=12)
a.op(32, p_sb_f, 12, t_float)             # ptr SB float
a.op(59, p_sb_st, var_w, 12)              # OpVariable StorageBuffer
a.op(59, p_sb_st, var_x, 12)
a.op(59, p_sb_st, var_y, 12)
a.op(30, t_pc, t_uint, t_uint, t_uint)    # push const struct
a.op(32, p_pc_st, 9, t_pc)                # ptr PushConstant struct (SC=9, not 8=Generic)
a.op(32, p_pc_u, 9, t_uint)
a.op(59, p_pc_st, var_pc, 9)
a.op(20, t_bool)                          # OpTypeBool
a.op(32, p_in_u, 1, t_uint)
a.op(43, t_uint, c_u0, 0)
a.op(43, t_uint, c_u1, 1)
a.op(43, t_uint, c_u2, 2)
a.op(43, t_uint, c_u3, 3)
a.op(43, t_uint, c_u4, 4)
a.op(43, t_float, c_f0, 0x00000000)
# (OpExtInstImport moved to import section above)

# ---- function ---------------------------------------------------------------
a.op(54, t_void, fn_main, 0, t_fn)        # OpFunction None
L_entry = a.id(); a.op(248, L_entry)      # OpLabel

gid_p  = a.id(); a.op(65, p_in_u, gid_p, var_gid, c_u0)   # &gid.x
gid    = a.id(); a.op(61, t_uint, gid, gid_p)             # load gid
m_p    = a.id(); a.op(65, p_pc_u, m_p, var_pc, c_u0)
m_val  = a.id(); a.op(61, t_uint, m_val, m_p)
n_p    = a.id(); a.op(65, p_pc_u, n_p, var_pc, c_u1)
n_val  = a.id(); a.op(61, t_uint, n_val, n_p)
k_p    = a.id(); a.op(65, p_pc_u, k_p, var_pc, c_u2)
k_val  = a.id(); a.op(61, t_uint, k_val, k_p)

mp3    = a.id(); a.op(128, t_uint, mp3, m_val, c_u3)      # M + 3
mb     = a.id(); a.op(134, t_uint, mb, mp3, c_u4)         # mb = ceil(M/4)
# M < 4 guard: if M < 4 -> mb == 0 -> div by zero. All cases have M >= 263,
# but keep it total: mb = UMax(mb, 1) below guards mb == 0.
# NOTE: mb = ceil(M/4) = (M+3)/4 - floor(M/4) under-covers the last partial
# 4-row block (measured: odd_263x17x4099 FAILed with rows 260..262 unwritten).
glsl   = a.id()  # placeholder, replaced below (we need the import id first)
# (fix: use set_g for ext insts)
mb = mb  # keep (ceil above; UMax(mb,1) still guards mb == 0)
# GLSL.std.450 instruction numbers verified against the SDK assembler
# (spirv-as symbolic -> spirv-dis raw): UMax = 41, UMin = 38. The set starts
# at 1 = Round, so the naive 40/39 guess is off by one and spirv-val rejects
# FMax-vs-uint (the old comment even said "FMax").
mb_max = a.id(); a.op(12, t_uint, mb_max, set_g, 41, mb, c_u1)  # mb = max(ceil(M/4),1)
mb = mb_max
tok   = a.id(); a.op(134, t_uint, tok, gid, mb)           # tok = gid / mb
rb    = a.id(); a.op(137, t_uint, rb, gid, mb)            # rb  = gid % mb
tokok = a.id(); a.op(176, t_bool, tokok, tok, n_val)      # tok < N

L_end  = a.id()
a.op(247, L_end, 0)                                       # OpSelectionMerge
L_then = a.id()
a.op(250, tokok, L_then, L_end)                           # OpBranchConditional

a.op(248, L_then)
base_x = a.id(); a.op(132, t_uint, base_x, tok, k_val)    # base_x = tok*K
row0   = a.id(); a.op(132, t_uint, row0, rb, c_u4)        # row0 = rb*4
mm1    = a.id(); a.op(128, t_uint, mm1, m_val, c_u1)      # M-1

# clamped rows + base_w[r]
row_c  = []; base_w = []
for r in range(4):
    rr   = a.id(); a.op(128, t_uint, rr, row0, [c_u0, c_u1, c_u2, c_u3][r])
    rc   = a.id(); a.op(12, t_uint, rc, set_g, 38, rr, mm1)  # UMin(rr, M-1) = GLSL 38
    bw   = a.id(); a.op(132, t_uint, bw, rc, k_val)
    row_c.append(rc); base_w.append(bw)

L_head = a.id(); a.op(249, L_head)                        # OpBranch L_head
a.op(248, L_head)
# phis: k, acc0..3
phi_k = a.id()
L_body = a.id(); L_cont = a.id(); L_exit = a.id()
# placeholders for body ids needed in phi incoming:
k_next = a.id(); accs = [a.id() for _ in range(4)]; acc_next = [a.id() for _ in range(4)]
# phi back-edge block is L_cont (the block that branches to L_head),
# NOT L_body - spirv-val: incoming block must be a predecessor of L_head.
a.op(245, t_uint, phi_k, c_u0, L_then, k_next, L_cont)    # OpPhi k
phi_acc = []
for i in range(4):
    pid = a.id()
    a.op(245, t_float, pid, c_f0, L_then, acc_next[i], L_cont)
    phi_acc.append(pid)
k_lt = a.id(); a.op(176, t_bool, k_lt, phi_k, k_val)
a.op(246, L_exit, L_cont, 0)                              # OpLoopMerge
a.op(250, k_lt, L_body, L_exit)

a.op(248, L_body)
xk_p = a.id(); xb = a.id()
a.op(128, t_uint, xb, base_x, phi_k)
a.op(65, p_sb_f, xk_p, var_x, c_u0, xb)
xk  = a.id(); a.op(61, t_float, xk, xk_p)
for i in range(4):
    wp = a.id(); wb = a.id()
    a.op(128, t_uint, wb, base_w[i], phi_k)
    a.op(65, p_sb_f, wp, var_w, c_u0, wb)
    wv = a.id(); a.op(61, t_float, wv, wp)
    pr = a.id(); a.op(133, t_float, pr, wv, xk)           # FMul
    a.op(129, t_float, acc_next[i], phi_acc[i], pr)       # FAdd
kn = a.id(); a.op(128, t_uint, kn, phi_k, c_u1)
# patch: k_next must equal kn -- remap by emitting phi with kn instead.
# (phi incoming recorded k_next placeholder; fix by rewriting that operand.)
for idx, wv in enumerate(a.w):
    if wv == k_next:
        a.w[idx] = kn
a.op(249, L_cont)                                         # OpBranch L_cont -> head
a.op(248, L_cont)
a.op(249, L_head)

a.op(248, L_exit)
# 4 guarded stores, chained selection constructs with distinct merge labels
cur = L_exit
for i in range(4):
    ro   = a.id(); a.op(128, t_uint, ro, row0, [c_u0, c_u1, c_u2, c_u3][i])
    ok   = a.id(); a.op(176, t_bool, ok, ro, m_val)       # row0+r < M
    mrg  = a.id(); st  = a.id()
    a.op(247, mrg, 0)
    a.op(250, ok, st, mrg)
    a.op(248, st)
    oi = a.id(); a.op(132, t_uint, oi, tok, m_val)        # tok*M
    o  = a.id(); a.op(128, t_uint, o, oi, ro)             # + row0+r
    yp = a.id(); a.op(65, p_sb_f, yp, var_y, c_u0, o)
    a.op(62, yp, phi_acc[i])                              # OpStore
    a.op(249, mrg)
    a.op(248, mrg)
    cur = mrg
a.op(249, L_end)

a.op(248, L_end)
a.op(253)                                                 # OpReturn
a.op(56)                                                  # OpFunctionEnd

words = a.finish()
print(f"instructions assembled, bound={words[3]}, total words={len(words)}")

# write .spv
with open(r'C:/Users/rr/AppData/Local/Temp/opencode/gemm_tiled.spv', 'wb') as f:
    f.write(struct.pack('<%dI' % len(words), *words))

# emit header
lines = []
lines.append('#ifndef MOKSHA_VULKAN_SPIRV_GEMM_TILED_H')
lines.append('#define MOKSHA_VULKAN_SPIRV_GEMM_TILED_H')
lines.append('')
lines.append('#include <cstddef>')
lines.append('#include <cstdint>')
lines.append('')
lines.append('namespace moksha {')
lines.append('')
lines.append('// ===========================================================================')
lines.append('// Tiled GEMM candidate (v1), clean-room hand-assembled SPIR-V 1.3.')
lines.append('// Generated by tools/gen_vk_gemm_tiled.py -- regenerate, do not hand-edit.')
lines.append('// Same interface as kMokshaSpirvUmaGemm (LocalSize 64, bindings 0/1/2 f32,')
lines.append('// push constants {M,N,K}) so the harness can share DSL/PL/descriptors.')
lines.append('//')
lines.append('// Tiling: 1 invocation = 4 W-rows x 1 token.')
lines.append('//   tok = gid / max(M/4,1);  row_block = gid % max(M/4,1)')
lines.append('//   Loads use UMin-clamped rows (in-bounds for any M); stores are')
lines.append('//   guarded per row (row0+r < M). X is loaded once per 4 rows and each')
lines.append('//   row runs an independent FMA chain (ILP vs the baseline serial chain).')
lines.append('// Offline-validated with spirv-val (SPIRV-Tools v2026.4).')
lines.append('// ===========================================================================')
lines.append('#define MOKSHA_SPV_OP_T(wc, op) ((static_cast<uint32_t>(wc) << 16) | static_cast<uint32_t>(op))')
lines.append('')
lines.append('alignas(16) inline constexpr uint32_t kMokshaSpirvGemmTiled[] = {')
lines.append('    0x07230203u, 0x00010300u, 0x00000000u, %du, 0x00000000u, // header (bound=%d)' % (words[3], words[3]))
# group remaining words 5 per line with instruction comments skipped (raw dump)
for i in range(5, len(words)):
    if (i - 5) % 6 == 0:
        lines.append('    ' + '0x%08Xu,' % words[i])
    else:
        lines[-1] += ' 0x%08Xu,' % words[i]
lines.append('};')
lines.append('')
lines.append('#undef MOKSHA_SPV_OP_T')
lines.append('')
lines.append('// Structural validator (module-specific: no subgroup capability needed).')
lines.append('inline bool validate_gemm_tiled_spirv_module(const uint32_t* words, size_t n) noexcept {')
lines.append('    if (!words || n < 10) return false;')
lines.append('    if (words[0] != 0x07230203u || words[1] != 0x00010300u) return false;')
lines.append('    const uint32_t bound = words[3];')
lines.append('    if (bound == 0 || bound > 512 || words[4] != 0) return false;')
lines.append('    size_t pc = 5; bool fn_end = false; uint32_t bind_mask = 0;')
lines.append('    while (pc < n) {')
lines.append('        const uint32_t wc = words[pc] >> 16, op = words[pc] & 0xFFFFu;')
lines.append('        if (wc == 0 || pc + wc > n) return false;')
lines.append('        if (op == 56 && wc == 1) fn_end = (pc + wc == n);')
lines.append('        if (op == 71 && wc == 4 && words[pc + 2] == 33u && words[pc + 3] < 8u)')
lines.append('            bind_mask |= (1u << words[pc + 3]);')
lines.append('        pc += wc;')
lines.append('    }')
lines.append('    return (pc == n) && fn_end && bind_mask == 0x7u;')
lines.append('}')
lines.append('')
lines.append('} // namespace moksha')
lines.append('')
lines.append('#endif // MOKSHA_VULKAN_SPIRV_GEMM_TILED_H')
with open(r'C:/Users/rr/Desktop/Moksha/src/kernels/vulkan/vk_spirv_gemm_tiled.h', 'w', newline='\n') as f:
    f.write('\n'.join(lines) + '\n')
print('header written: src/kernels/vulkan/vk_spirv_gemm_tiled.h')
