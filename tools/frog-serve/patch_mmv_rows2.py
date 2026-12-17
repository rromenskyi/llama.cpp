"""GCN: Q4_K / Q6_K mat-vec with 2 rows per workgroup (instead of 4) for smaller matrices,
where 4 rows leave too few workgroups to keep the CUs busy."""
import re


def sub(path, old, new, count=1):
    s = open(path).read()
    n = s.count(old)
    assert n == count, (path, n, old[:90])
    open(path, "w").write(s.replace(old, new))


H = "ggml/src/ggml-vulkan/ggml-vulkan-types.h"
sub(H, """    vk_pipeline pipeline_dequant_mul_mat_vec_f32_f32[DMMV_WG_SIZE_COUNT][GGML_TYPE_COUNT][mul_mat_vec_max_cols];
""", """    vk_pipeline pipeline_dequant_mul_mat_vec_f32_f32[DMMV_WG_SIZE_COUNT][GGML_TYPE_COUNT][mul_mat_vec_max_cols];
    // GCN: k-quant variants with half the rows per workgroup, for matrices too small to fill the GPU
    vk_pipeline pipeline_dequant_mul_mat_vec_f32_f32_gcn_rows2[GGML_TYPE_COUNT];
""")

V = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
s = open(V).read()
lines = s.split("\n")
idx = [k for k, l in enumerate(lines) if "pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i]" in l]
assert len(idx) == 1
q4 = [l for l in lines if "pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q4_K][i]" in l]
q6 = [l for l in lines if "pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i]" in l]
assert len(q4) == 1 and len(q6) == 1


def variant(line, t):
    l = line.replace(f"pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_{t}][i]", f"pipeline_dequant_mul_mat_vec_f32_f32_gcn_rows2[GGML_TYPE_{t}]")
    l = l.replace(f'"mul_mat_vec_{t.lower()}_f32_f32"', f'"mul_mat_vec_{t.lower()}_f32_f32_rows2"')
    assert l.count("{rm_kq, 1, 1}") == 1 and l.count("rm_kq, i+1}") == 1, l
    l = l.replace("{rm_kq, 1, 1}", "{rm_kq / 2, 1, 1}").replace("rm_kq, i+1}", "rm_kq / 2, 1}")
    return "    " + l.strip()


block = ["            if (w == DMMV_WG_SIZE_SUBGROUP && i == 0 && device->architecture == AMD_GCN && rm_kq >= 2) {",
         "    " + variant(q4[0], "Q4_K").strip().join(["            ", ""]),
         "    " + variant(q6[0], "Q6_K").strip().join(["            ", ""]),
         "            }"]
block[1] = "                " + variant(q4[0], "Q4_K").strip()
block[2] = "                " + variant(q6[0], "Q6_K").strip()
lines[idx[0] + 1:idx[0] + 1] = block
s = "\n".join(lines)
open(V, "w").write(s)

sub(V, """    if (b_type == GGML_TYPE_Q8_1) {
        if (ctx->device->vendor_id == VK_VENDOR_ID_INTEL) {
            dmmv_wg = DMMV_WG_SIZE_SUBGROUP;
        }
        return ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[dmmv_wg][a_type][num_cols-1];
    }
""", """    if (b_type == GGML_TYPE_Q8_1) {
        if (ctx->device->vendor_id == VK_VENDOR_ID_INTEL) {
            dmmv_wg = DMMV_WG_SIZE_SUBGROUP;
        }
        return ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[dmmv_wg][a_type][num_cols-1];
    }

    if (ctx->device->architecture == AMD_GCN && (dmmv_wg == DMMV_WG_SIZE_SUBGROUP || k <= 4096) && b_type == GGML_TYPE_F32 && num_cols == 1 &&
        ctx->device->pipeline_dequant_mul_mat_vec_f32_f32_gcn_rows2[a_type]) {
        // 4 rows per workgroup leave too few workgroups on smaller matrices (measured on a D700, decode shapes
        // of 2560-wide models): Q4_K wins up to ~2560 x 4096 and loses from 2560 x 9216, Q6_K wins up to
        // 12288 x 2560 and loses on a 248320-row output layer; also ahead of the 256-wide workgroups for few
        // rows unless k is long (64 x 2560 Q4_K: 25 -> 16 us)
        static const uint64_t max_q4_k = getenv("GGML_VK_GCN_DMMV_ROWS2_Q4_K") ? atoll(getenv("GGML_VK_GCN_DMMV_ROWS2_Q4_K")) : 16ull << 20;
        static const uint64_t max_q6_k = getenv("GGML_VK_GCN_DMMV_ROWS2_Q6_K") ? atoll(getenv("GGML_VK_GCN_DMMV_ROWS2_Q6_K")) : 64ull << 20;
        const uint64_t mk = (uint64_t) m * k;
        if ((a_type == GGML_TYPE_Q4_K && mk <= max_q4_k) || (a_type == GGML_TYPE_Q6_K && mk <= max_q6_k)) {
            return ctx->device->pipeline_dequant_mul_mat_vec_f32_f32_gcn_rows2[a_type];
        }
    }
""")
print("patched")
