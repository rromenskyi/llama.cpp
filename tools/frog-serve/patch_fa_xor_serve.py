"""Scalar FA on GCN: exchange across the two halves of a wave64 through shared memory.

GCN1 has no DPP or ds_bpermute; ds_swizzle only reaches lanes within a half, so ACO lowers
subgroupShuffleXor(x, 32) to one v_readlane per lane (64 per value). The scalar FA shader does
that for every output element in its final reduction, about 300 us per decode call on a D700.
"""


def sub(path, old, new, count=1):
    s = open(path).read()
    n = s.count(old)
    assert n == count, (path, n, old[:90])
    open(path, "w").write(s.replace(old, new))


D = "ggml/src/ggml-vulkan/vulkan-shaders/"
sub(D + "flash_attn_base.glsl",
    "const bool USE_SPARSE      = (Flags & 16) != 0;\n",
    "const bool USE_SPARSE      = (Flags & 16) != 0;\n"
    "// scalar path: exchange across wave64 halves through shared memory (no cross-half swizzle on GCN)\n"
    "const bool XOR_SHMEM       = (Flags & 4096) != 0;\n")

C = D + "flash_attn.comp"
sub(C, "#extension GL_KHR_shader_subgroup_shuffle : enable\n",
    "#extension GL_KHR_shader_subgroup_basic : enable\n#extension GL_KHR_shader_subgroup_shuffle : enable\n")
sub(C, """shared FLOAT_TYPEV4 tmpshv4[tmpsh_size];
""", """shared FLOAT_TYPEV4 tmpshv4[tmpsh_size];

// XOR_SHMEM: a shuffle by 32 or more lanes goes through shared memory, each wave uses its own slots
shared vec4 xorsh[XOR_SHMEM ? WorkGroupSize : 1];

vec4 xor_shmem(vec4 v, uint32_t s) {
    const uint32_t t = gl_LocalInvocationIndex;
    xorsh[t] = v;
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    const vec4 r = xorsh[t ^ s];
    subgroupBarrier();
    return r;
}

float fa_shuffle_xor(float v, uint32_t s) {
    if (XOR_SHMEM && s >= 32) {
        return xor_shmem(vec4(v), s).x;
    }
    return subgroupShuffleXor(v, s);
}

#if defined(FLOAT16)
float16_t fa_shuffle_xor(float16_t v, uint32_t s) {
    if (XOR_SHMEM && s >= 32) {
        return float16_t(xor_shmem(vec4(float(v)), s).x);
    }
    return subgroupShuffleXor(v, s);
}

f16vec4 fa_shuffle_xor(f16vec4 v, uint32_t s) {
    if (XOR_SHMEM && s >= 32) {
        return f16vec4(xor_shmem(vec4(v), s));
    }
    return subgroupShuffleXor(v, s);
}
#endif

vec4 fa_shuffle_xor(vec4 v, uint32_t s) {
    if (XOR_SHMEM && s >= 32) {
        return xor_shmem(v, s);
    }
    return subgroupShuffleXor(v, s);
}
""")
sub(C, "                    Sf[r][c] += subgroupShuffleXor(Sf[r][c], s);\n",
    "                    Sf[r][c] += fa_shuffle_xor(Sf[r][c], s);\n")
sub(C, "                rowmaxf = max(rowmaxf, subgroupShuffleXor(rowmaxf, s));\n",
    "                rowmaxf = max(rowmaxf, fa_shuffle_xor(rowmaxf, s));\n")
sub(C, "                Lf[r] += subgroupShuffleXor(Lf[r], s);\n",
    "                Lf[r] += fa_shuffle_xor(Lf[r], s);\n")
sub(C, "                        Of[r][d] += subgroupShuffleXor(Of[r][d], s);\n",
    "                        Of[r][d] += fa_shuffle_xor(Of[r][d], s);\n")

V = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
sub(V, """    const uint32_t subgroup_size = params.disable_subgroups ? 0 : params.subgroup_size;

    return vk_fa_pipeline_state{""", """    const uint32_t subgroup_size = params.disable_subgroups ? 0 : params.subgroup_size;

    // GCN has no cross-half wave64 swizzle, the scalar shader exchanges those lanes through shared memory
    static const bool gcn_xor_shuffle = getenv("GGML_VK_FA_GCN_XOR_SHUFFLE") != nullptr;
    if (params.path == FA_SCALAR && device->architecture == AMD_GCN && subgroup_size == 64 && !gcn_xor_shuffle) {
        flags |= FA_FLAG_XOR_SHMEM;
    }

    return vk_fa_pipeline_state{""")
sub(V, """vk_fa_pipeline_state get_fa_pipeline_state(""", """// scalar: shuffles across wave64 halves go through shared memory
static constexpr uint32_t FA_FLAG_XOR_SHMEM = 4096;

vk_fa_pipeline_state get_fa_pipeline_state(""")
print("patched")

sub(V, """    const uint32_t total_size = tmpsh + tmpshv4 + masksh + iq_shmem + Qf + kvsh + kblocksh_size;
    const bool supported = total_size <= device->properties.limits.maxComputeSharedMemorySize;
""", """    // xorsh, see FA_FLAG_XOR_SHMEM
    const uint32_t xorsh = (device->architecture == AMD_GCN && params.subgroup_size == 64 && !params.disable_subgroups) ? wg_size * 4 * sizeof(float) : 0;

    const uint32_t total_size = tmpsh + tmpshv4 + masksh + iq_shmem + Qf + kvsh + kblocksh_size + xorsh;
    const bool supported = total_size <= device->properties.limits.maxComputeSharedMemorySize;
""")
print("patched shmem")
