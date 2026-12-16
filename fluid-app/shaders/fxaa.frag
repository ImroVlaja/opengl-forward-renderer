// FXAA (NVIDIA, T. Lottes; klasicna "PC" verzija): uglacava nazubljene ivice po smjeru gradijenta svjetline.
// Ulaz je slika nakon tone mappinga (kopija zadnjeg bafera), izlaz ide nazad u isti pravougaonik.
uniform sampler2D uTex;
uniform vec2 uOrigin;    // donji lijevi ugao viewporta [px]
uniform vec2 uInvSize;   // 1 / velicina viewporta
out vec4 FragColor;

const float kReduceMin = 1.0 / 128.0;
const float kReduceMul = 1.0 / 8.0;
const float kSpanMax = 8.0;

float Luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main()
{
    vec2 uv = (gl_FragCoord.xy - uOrigin) * uInvSize;
    vec3 rgbNW = texture(uTex, uv + vec2(-1.0, -1.0) * uInvSize).rgb;
    vec3 rgbNE = texture(uTex, uv + vec2( 1.0, -1.0) * uInvSize).rgb;
    vec3 rgbSW = texture(uTex, uv + vec2(-1.0,  1.0) * uInvSize).rgb;
    vec3 rgbSE = texture(uTex, uv + vec2( 1.0,  1.0) * uInvSize).rgb;
    vec3 rgbM  = texture(uTex, uv).rgb;

    float lumaNW = Luma(rgbNW), lumaNE = Luma(rgbNE), lumaSW = Luma(rgbSW), lumaSE = Luma(rgbSE), lumaM = Luma(rgbM);
    float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));

    vec2 dir;
    dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));
    float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 * kReduceMul), kReduceMin);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-kSpanMax), vec2(kSpanMax)) * uInvSize;

    vec3 rgbA = 0.5 * (texture(uTex, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
                       texture(uTex, uv + dir * (2.0 / 3.0 - 0.5)).rgb);
    vec3 rgbB = rgbA * 0.5 + 0.25 * (texture(uTex, uv + dir * -0.5).rgb +
                                     texture(uTex, uv + dir *  0.5).rgb);
    float lumaB = Luma(rgbB);
    FragColor = vec4((lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB, 1.0);
}
