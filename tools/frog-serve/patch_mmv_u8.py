"""Mat-vec k-quant shaders: byte-to-float via explicit byte extracts, which ACO turns into one
v_cvt_f32_ubyteN each; vec4(unpack8(x)) became a shift plus v_cvt_f32_ubyte0 per byte on GCN."""
import re, sys

D = "ggml/src/ggml-vulkan/vulkan-shaders/"
files = sys.argv[1:] or ["mul_mat_vec_q4_k.comp"]

B = D + "mul_mat_vec_base.glsl"
s = open(B).read()
helper = """
// four unsigned bytes to floats; explicit extracts map to v_cvt_f32_ubyte0..3 on AMD
vec4 u8x4_to_vec4(const uint32_t x) {
    return vec4(float(x & 0xFFu), float((x >> 8) & 0xFFu), float((x >> 16) & 0xFFu), float(x >> 24));
}
"""
if "u8x4_to_vec4" not in s:
    anchor = "void reduce_result("
    i = s.index(anchor)
    # put it before the first reduce_result definition, outside any #if branch: at the top after includes
    j = s.index("\n", s.index("#include", 0)) + 1 if "#include" in s else 0
    s = s[:j] + helper + s[j:]
    open(B, "w").write(s)

for f in files:
    p = D + f
    t = open(p).read()
    n = len(re.findall(r"vec4\(unpack8\(", t))
    # vec4(unpack8(EXPR)) -> u8x4_to_vec4(EXPR); EXPR has balanced parens
    out, i = [], 0
    while True:
        k = t.find("vec4(unpack8(", i)
        if k < 0:
            out.append(t[i:]); break
        # skip i8vec4 / other prefixes
        out.append(t[i:k])
        start = k + len("vec4(unpack8(")
        depth, m = 2, start
        while depth:
            if t[m] == "(": depth += 1
            elif t[m] == ")": depth -= 1
            m += 1
        expr = t[start:m-2]
        out.append("u8x4_to_vec4(" + expr + ")")
        i = m
    open(p, "w").write("".join(out))
    print(f, n)
