"""Temporary: FROG_MMV_CASES perf cases (decode mat-vec shapes of FrogNano / Frog4) and FROG_RM_KQ / FROG_RM_STDQ knobs."""


def sub(path, old, new, count=1):
    s = open(path).read()
    n = s.count(old)
    assert n == count, (path, n, old[:90])
    open(path, "w").write(s.replace(old, new))


T = "tests/test-backend-ops.cpp"
sub(T, """static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {
    std::vector<std::unique_ptr<test_case>> test_cases;
""", """static std::vector<std::unique_ptr<test_case>> make_test_cases_perf() {
    std::vector<std::unique_ptr<test_case>> test_cases;

    if (getenv("FROG_MMV_CASES")) {
        struct mmv { ggml_type t; int m, k; };
        for (mmv c : std::vector<mmv>{
                {GGML_TYPE_Q4_K, 9216, 2560}, {GGML_TYPE_Q4_K, 2560, 9216}, {GGML_TYPE_Q4_K, 8192, 2560},
                {GGML_TYPE_Q6_K, 2560, 9216}, {GGML_TYPE_Q5_K, 9216, 2560},
                {GGML_TYPE_Q8_0, 9216, 2560}, {GGML_TYPE_F16, 9216, 2560},
                {GGML_TYPE_Q8_0, 260, 10240}, {GGML_TYPE_Q8_0, 10240, 256}, {GGML_TYPE_Q4_K, 2560, 1024} }) {
            test_cases.emplace_back(new test_mul_mat(c.t, GGML_TYPE_F32, c.m, 1, c.k, {1, 1}, {1, 1}));
        }
        return test_cases;
    }
""")

V = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
sub(V, """        if (device->architecture == AMD_GCN) {
            rm_stdq = 2;
            rm_kq = 4;
            rm_stdq_int = 4;
        }
""", """        if (device->architecture == AMD_GCN) {
            rm_stdq = 2;
            rm_kq = 4;
            rm_stdq_int = 4;
            if (getenv("FROG_RM_KQ")) { rm_kq = atoi(getenv("FROG_RM_KQ")); }
            if (getenv("FROG_RM_STDQ")) { rm_stdq = atoi(getenv("FROG_RM_STDQ")); }
        }
""")
print("patched")
