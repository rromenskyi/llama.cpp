"""Q4_K mat-vec: the 16-byte block header (dm + all 12 scale bytes) in one 16-byte load, the two
qs words from one per-row base; was a dword, three ushort and two dword loads with their own
address arithmetic per row."""


def sub(path, old, new, count=1):
    s = open(path).read()
    n = s.count(old)
    assert n == count, (path, n, old[:90])
    open(path, "w").write(s.replace(old, new))


P = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp"
sub(P, """layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
""", """layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;

// raw views of A: a block is 144 bytes = 9 uvec4 = 36 words (dm, 12 scale bytes, 128 qs bytes)
layout (binding = 0) readonly buffer A_RAW4 {uvec4 data_a_raw4[];};
layout (binding = 0) readonly buffer A_RAW32 {uint32_t data_a_raw32[];};
""")
sub(P, """    [[unroll]] for (uint n = 0; n < num_rows; ++n) {
        const uint ib0 = a_offset + (first_row+n)*num_blocks_per_row;
        const FLOAT_TYPEV2 dm = FLOAT_TYPEV2(data_a[ib0 + i].dm);

        const uint32_t scale0_u32 = data_a_packed16[ib0 + i].scales[v_im    ];
        const uint32_t scale4_u32 = data_a_packed16[ib0 + i].scales[v_im + 2];
        const uint32_t scale8_u32 = data_a_packed16[ib0 + i].scales[v_im + 4];
""", """    const uint sh = 16 * v_im;
    [[unroll]] for (uint n = 0; n < num_rows; ++n) {
        const uint ib = a_offset + (first_row+n)*num_blocks_per_row + i;
        const uvec4 hdr = data_a_raw4[ib * 9];
        const FLOAT_TYPEV2 dm = FLOAT_TYPEV2(unpackHalf2x16(hdr.x));

        // 16-bit scale words v_im, v_im + 2, v_im + 4
        const uint32_t scale0_u32 = (hdr.y >> sh) & 0xFFFF;
        const uint32_t scale4_u32 = (hdr.z >> sh) & 0xFFFF;
        const uint32_t scale8_u32 = (hdr.w >> sh) & 0xFFFF;
""")
sub(P, """        const uint32_t qs0_u32 = data_a_packed32[ib0 + i].qs[q_offset / 4];
        const uint32_t qs64_u32 = data_a_packed32[ib0 + i].qs[q_offset / 4 + 16];
""", """        const uint qbase = ib * 36 + 4 + q_offset / 4;
        const uint32_t qs0_u32 = data_a_raw32[qbase];
        const uint32_t qs64_u32 = data_a_raw32[qbase + 16];
""")
print("patched")
