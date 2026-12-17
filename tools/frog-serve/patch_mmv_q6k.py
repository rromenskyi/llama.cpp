"""Q6_K mat-vec: bytes to floats with v_cvt_f32_ubyteN, and the -32 offset applied to the sums of B
(loaded once per superblock, not per row): 4 FMAs per row instead of 16 subtractions."""


def sub(path, old, new, count=1):
    s = open(path).read()
    n = s.count(old)
    assert n == count, (path, n, old[:90])
    open(path, "w").write(s.replace(old, new))


P = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp"
sub(P, """    const uint y_idx = i * QUANT_K + y_offset;

    [[unroll]] for (uint n = 0; n < num_rows; ++n) {""", """    const uint y_idx = i * QUANT_K + y_offset;

    // B does not depend on the row: load it once, with its sums for the -32 offset
    vec4 by0[NUM_COLS], by32[NUM_COLS], by64[NUM_COLS], by96[NUM_COLS], bsum[NUM_COLS];
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        const uint bi = i < num_blocks_per_row ? (j*p.batch_stride_b + b_offset + y_idx) / 4 : 0;
        by0[j]  = vec4(data_b_v4[bi     ]);
        by32[j] = vec4(data_b_v4[bi +  8]);
        by64[j] = vec4(data_b_v4[bi + 16]);
        by96[j] = vec4(data_b_v4[bi + 24]);
        bsum[j] = vec4(dot(by0[j], vec4(1.0)), dot(by32[j], vec4(1.0)), dot(by64[j], vec4(1.0)), dot(by96[j], vec4(1.0)));
    }

    [[unroll]] for (uint n = 0; n < num_rows; ++n) {""")
for k in range(4):
    sub(P, f"        const vec4 q{k} = vec4(unpack8(q{k}_u32)) - 32;\n",
        f"        const vec4 q{k} = u8x4_to_vec4(q{k}_u32);\n")
sub(P, """        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            vec4 by0  = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4     ]);
            vec4 by32 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 +  8]);
            vec4 by64 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 + 16]);
            vec4 by96 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 + 24]);

            FLOAT_TYPE sum[4] = {0, 0, 0, 0};
            [[unroll]] for (uint l = 0; l < 4; ++l) {
                sum[0] = fma(FLOAT_TYPE(by0[l]), q0[l], sum[0]);
                sum[1] = fma(FLOAT_TYPE(by32[l]), q1[l], sum[1]);
                sum[2] = fma(FLOAT_TYPE(by64[l]), q2[l], sum[2]);
                sum[3] = fma(FLOAT_TYPE(by96[l]), q3[l], sum[3]);
            }
""", """        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            // q is stored + 32: sum(b * (q - 32)) = sum(b * q) - 32 * sum(b)
            FLOAT_TYPE sum[4] = {FLOAT_TYPE(-32.0 * bsum[j].x), FLOAT_TYPE(-32.0 * bsum[j].y), FLOAT_TYPE(-32.0 * bsum[j].z), FLOAT_TYPE(-32.0 * bsum[j].w)};
            [[unroll]] for (uint l = 0; l < 4; ++l) {
                sum[0] = fma(FLOAT_TYPE(by0[j][l]), q0[l], sum[0]);
                sum[1] = fma(FLOAT_TYPE(by32[j][l]), q1[l], sum[1]);
                sum[2] = fma(FLOAT_TYPE(by64[j][l]), q2[l], sum[2]);
                sum[3] = fma(FLOAT_TYPE(by96[j][l]), q3[l], sum[3]);
            }
""")
print("patched")
