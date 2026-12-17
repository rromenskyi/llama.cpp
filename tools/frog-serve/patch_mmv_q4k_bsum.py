"""Q4_K mat-vec: load the B values once per superblock (not per row) and apply the sub-block
minimums to the sums of B, 4 FMAs per row instead of 16."""


def sub(path, old, new, count=1):
    s = open(path).read()
    n = s.count(old)
    assert n == count, (path, n, old[:90])
    open(path, "w").write(s.replace(old, new))


P = "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp"
sub(P, """    const uint y1_idx = i * QUANT_K + y_offset;
    const uint y2_idx = y1_idx + 128;

    [[unroll]] for (uint n = 0; n < num_rows; ++n) {""", """    const uint y1_idx = i * QUANT_K + y_offset;
    const uint y2_idx = y1_idx + 128;

    // B does not depend on the row: load it once, with its sums for the sub-block minimums
    vec4 by10[NUM_COLS], by132[NUM_COLS], by20[NUM_COLS], by232[NUM_COLS], bsum[NUM_COLS];
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        by10[j]  = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y1_idx) / 4    ]);
        by132[j] = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y1_idx) / 4 + 8]);
        by20[j]  = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y2_idx) / 4    ]);
        by232[j] = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y2_idx) / 4 + 8]);
        bsum[j] = vec4(dot(by10[j], vec4(1.0)), dot(by132[j], vec4(1.0)), dot(by20[j], vec4(1.0)), dot(by232[j], vec4(1.0)));
    }

    [[unroll]] for (uint n = 0; n < num_rows; ++n) {""")
sub(P, """        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            vec4 by10 =  vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y1_idx) / 4    ]);
            vec4 by132 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y1_idx) / 4 + 8]);
            vec4 by20 =  vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y2_idx) / 4    ]);
            vec4 by232 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y2_idx) / 4 + 8]);

            const FLOAT_TYPE sx = fma(FLOAT_TYPE(by10.x),      q4_0,  fma(FLOAT_TYPE(by10.y),  q4_1,  fma(FLOAT_TYPE(by10.z),  q4_2,  FLOAT_TYPE(by10.w) *  q4_3)));
            const FLOAT_TYPE sy = fma(FLOAT_TYPE(by132.x),     q4_4,  fma(FLOAT_TYPE(by132.y), q4_5,  fma(FLOAT_TYPE(by132.z), q4_6,  FLOAT_TYPE(by132.w) * q4_7)));
            const FLOAT_TYPE sz = fma(FLOAT_TYPE(by20.x),      q4_8,  fma(FLOAT_TYPE(by20.y),  q4_9,  fma(FLOAT_TYPE(by20.z),  q4_10, FLOAT_TYPE(by20.w) *  q4_11)));
            const FLOAT_TYPE sw = fma(FLOAT_TYPE(by232.x),     q4_12, fma(FLOAT_TYPE(by232.y), q4_13, fma(FLOAT_TYPE(by232.z), q4_14, FLOAT_TYPE(by232.w) * q4_15)));
            const FLOAT_TYPE smin =
                fma(FLOAT_TYPE(by10.x), sc2, fma(FLOAT_TYPE(by132.x), sc3, fma(FLOAT_TYPE(by20.x), sc6, fma(FLOAT_TYPE(by232.x), sc7,
                fma(FLOAT_TYPE(by10.y), sc2, fma(FLOAT_TYPE(by132.y), sc3, fma(FLOAT_TYPE(by20.y), sc6, fma(FLOAT_TYPE(by232.y), sc7,
                fma(FLOAT_TYPE(by10.z), sc2, fma(FLOAT_TYPE(by132.z), sc3, fma(FLOAT_TYPE(by20.z), sc6, fma(FLOAT_TYPE(by232.z), sc7,
                fma(FLOAT_TYPE(by10.w), sc2, fma(FLOAT_TYPE(by132.w), sc3, fma(FLOAT_TYPE(by20.w), sc6,     FLOAT_TYPE(by232.w) * sc7)))))))))))))));
""", """        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            const FLOAT_TYPE sx = fma(FLOAT_TYPE(by10[j].x),      q4_0,  fma(FLOAT_TYPE(by10[j].y),  q4_1,  fma(FLOAT_TYPE(by10[j].z),  q4_2,  FLOAT_TYPE(by10[j].w) *  q4_3)));
            const FLOAT_TYPE sy = fma(FLOAT_TYPE(by132[j].x),     q4_4,  fma(FLOAT_TYPE(by132[j].y), q4_5,  fma(FLOAT_TYPE(by132[j].z), q4_6,  FLOAT_TYPE(by132[j].w) * q4_7)));
            const FLOAT_TYPE sz = fma(FLOAT_TYPE(by20[j].x),      q4_8,  fma(FLOAT_TYPE(by20[j].y),  q4_9,  fma(FLOAT_TYPE(by20[j].z),  q4_10, FLOAT_TYPE(by20[j].w) *  q4_11)));
            const FLOAT_TYPE sw = fma(FLOAT_TYPE(by232[j].x),     q4_12, fma(FLOAT_TYPE(by232[j].y), q4_13, fma(FLOAT_TYPE(by232[j].z), q4_14, FLOAT_TYPE(by232[j].w) * q4_15)));
            const FLOAT_TYPE smin = fma(FLOAT_TYPE(bsum[j].x), sc2, fma(FLOAT_TYPE(bsum[j].y), sc3, fma(FLOAT_TYPE(bsum[j].z), sc6, FLOAT_TYPE(bsum[j].w) * sc7)));
""")
print("patched")
