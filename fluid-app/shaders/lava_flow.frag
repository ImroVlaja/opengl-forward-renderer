// Povrsina rijeke lave: tamna kora razbijena u ploce, izmedju njih uzarene pukotine. Ploce putuju nizbrdo; uz rubove
// (nasipi) i sto je lava starija i hladnija, kore je vise. Celo je zaobljen jezik. Boja je HDR (svijetli dio daje bloom).
in vec2  vFlow;
in float vReach;
in float vDTds;
flat in float vRiver;

uniform float uTime;
uniform float uEnd;
uniform float uBrightness;

out vec4 FragColor;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p)
{
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p)
{
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; ++i) { v += a * noise(p); p = p * 2.03 + vec2(1.7, 9.2); a *= 0.5; }
    return v;
}

// uzarena lava: tamnocrvena -> narandzasta -> zuta (HDR)
vec3 glowColor(float t)
{
    vec3 c = mix(vec3(0.35, 0.02, 0.0), vec3(2.6, 0.55, 0.05), smoothstep(0.0, 0.55, t));
    return mix(c, vec3(5.5, 2.6, 0.7), smoothstep(0.6, 1.0, t));
}

void main()
{
    float across = vFlow.y;
    // jezik na celu: sredina stigne prva
    float tFront = vReach + vDTds * 0.012 * across * across;
    if (uTime < tFront) discard;
    float age = uTime - vReach;

    // dovod lave: pun za vrijeme erupcije, poslije se rijeka hladi; ploce kore usporavaju
    float supply = uTime < uEnd ? 1.0 : exp(-(uTime - uEnd) / 3.0);
    float flowT = min(uTime, uEnd) + (uTime > uEnd ? 2.0 * (1.0 - exp(-(uTime - uEnd) / 2.0)) : 0.0);
    vec2 q = vec2(vFlow.x * 48.0 - flowT * 3.2, across * 2.4 + vRiver * 13.7);
    float plates = fbm(q);
    float cracks = 1.0 - smoothstep(0.02, 0.10, abs(plates - 0.5));   // tanke linije izmedju ploca

    float crust = 0.25 + 0.45 * (age / (age + 2.5)) + 0.55 * (1.0 - supply) + 0.5 * pow(abs(across), 3.0);
    crust = clamp(crust, 0.0, 1.0);
    float nearVent = mix(1.0, 0.7, clamp(vFlow.x / 0.35, 0.0, 1.0));
    float front = exp(-max(age, 0.0) / 0.5);                               // celo je svjeze i svijetli jace
    float open = max(cracks, 1.0 - smoothstep(crust - 0.15, crust + 0.15, plates));   // otvorena (uzarena) lava
    float heat = supply * nearVent * mix(0.45, 1.0, open) + 0.5 * front;
    heat *= mix(0.08, 1.0, open);

    vec3 rock = vec3(0.030, 0.025, 0.022) * (0.7 + 0.6 * noise(q * 3.0));
    vec3 c = rock + glowColor(clamp(heat, 0.0, 1.0)) * heat * uBrightness;
    FragColor = vec4(c, 1.0);
}
