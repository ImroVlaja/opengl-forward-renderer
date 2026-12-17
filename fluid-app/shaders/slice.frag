// Velicina brzine na presjeku: r = |u| [m/s], g = udio fluida (0 u zidu). Boje "turbo" (plavo sporo, crveno brzo)
// i tanke izolinije na svakoj desetini skale.
in vec2 vUV;

uniform sampler2D uField;
uniform float uMaxSpeed;
uniform float uAlpha;
uniform int   uContours;

out vec4 FragColor;

vec3 turbo(float x)
{
    // polinomska aproksimacija mape "Turbo" (Google, Apache-2.0)
    const vec4 kr4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kg4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 kb4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const vec2 kr2 = vec2(-152.94239396, 59.28637943);
    const vec2 kg2 = vec2(4.27729857, 2.82956604);
    const vec2 kb2 = vec2(-89.90310912, 27.34824973);
    x = clamp(x, 0.0, 1.0);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x);
    vec2 v2 = v4.zw * v4.z;
    return vec3(dot(v4, kr4) + dot(v2, kr2), dot(v4, kg4) + dot(v2, kg2), dot(v4, kb4) + dot(v2, kb2));
}

// Renderer poslije radi ACES tone mapping (ekspozicija 1) i pise u sRGB framebuffer. Boja mape je vec u sRGB, pa se
// prevede u linearnu i kroz inverzni ACES, da na ekranu bude bas boja mape. Ograniceno na 0.8 (h <= ~1, ispod praga
// blooma), pa najsvjetlije boje ne svijetle.
float AcesInverse(float L)
{
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    L = clamp(L, 0.0, 0.8);
    float A = L * c - a, B = L * d - b, C = L * e;
    return (-B - sqrt(max(B * B - 4.0 * A * C, 0.0))) / (2.0 * A);
}

void main()
{
    vec2 f = texture(uField, vUV).rg;
    float inside = smoothstep(0.35, 0.65, f.g);
    if (inside <= 0.0) discard;
    float s = clamp(f.r / max(uMaxSpeed, 1e-4), 0.0, 1.0);
    vec3 c = turbo(s);
    if (uContours != 0) {
        float t = s * 10.0;
        float w = fwidth(t);
        float line = 1.0 - smoothstep(0.0, 1.2 * w, abs(fract(t + 0.5) - 0.5));
        c *= 1.0 - 0.35 * line * step(0.02, s);
    }
    vec3 lin = pow(clamp(c, 0.0, 1.0), vec3(2.2));
    c = vec3(AcesInverse(lin.r), AcesInverse(lin.g), AcesInverse(lin.b));
    FragColor = vec4(c, uAlpha * inside);
}
