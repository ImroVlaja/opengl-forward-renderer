// Volume ray-casting dima i vatre. Sve je u prostoru simulacije: domena [0,1]^3, z je gore, duzina u metrima.
// Izlaz je premnozena boja (blend ONE, ONE_MINUS_SRC_ALPHA) u HDR framebuffer renderera; tone mapping i
// bloom renderera se primjenjuju poslije, kao na ostatak scene.
//
// Kao u nasem VTK vieweru (vtkGPUVolumeRayCastMapper): boja i prozirnost po koncentraciji iz tablice (SceneStyle),
// prozirnost je zadana za duzinu 2h (SetScalarOpacityUnitDistance), pa se za korak ds racuna 1 - (1 - a)^(ds / 2h).
// (#version dodaje ShaderProgram renderera.)

in vec3 vSimPos;
out vec4 FragColor;

uniform sampler3D uField;     // r = koncentracija c [0,1], g = temperatura theta
uniform sampler3D uSolid;     // r = 1 u cvrstim celijama
uniform sampler2D uLut;       // 256 x 2: red 0 dim, red 1 vatra; rgb boja, a prozirnost (za duzinu uUnitDist)
uniform vec3  uCamSim;
uniform vec3  uToLight;       // jedinicni vektor prema svjetlu
uniform vec3  uLightColor;
uniform float uN;             // celija po osi
uniform float uStep;          // korak zrake [m]
uniform float uUnitDist;      // duzina za koju vazi prozirnost iz tablice [m]
uniform int   uShadowSteps;
uniform int   uSmooth;        // 1: trikubno (B-spline) uzorkovanje
uniform int   uShade;         // 1: dim je osvijetljen; 0: boja je sama boja (tinta)
uniform float uAmbient;
uniform float uDiffuse;
uniform int   uFire;          // 1: dio dima je vatra (po starosti theta / c)
uniform float uFireStart;
uniform float uFireFull;
uniform float uFireRatio;
uniform float uFireIntensity;
uniform sampler2D uDepth;     // kopija depth buffera scene (neprozirna geometrija)
uniform int   uHaveDepth;
uniform vec4  uViewport;      // x, y, sirina, visina [px]
uniform mat4  uInvViewProj;
uniform mat4  uWorldToSim;
// Voda do nivoa (S4, S5), kao buildWater u nasem vieweru: bistra, blago tirkizna, povrsina sa odsjajem.
uniform int   uWater;
uniform float uWaterLevel;    // z povrsine [m]
uniform vec3  uWaterColor;
uniform float uWallAlpha;     // prozirnost jednog zida vode (staklo + voda), kao lice kocke vode u vieweru
uniform vec3  uSurfaceColor;
uniform float uSurfaceAlpha;

// Presjek zrake sa [0,1]^3 (slab metoda): (tUlaz, tIzlaz).
vec2 BoxHit(vec3 ro, vec3 rd)
{
    vec3 inv = 1.0 / rd;
    vec3 t0 = (vec3(0.0) - ro) * inv;
    vec3 t1 = (vec3(1.0) - ro) * inv;
    vec3 tmin = min(t0, t1);
    vec3 tmax = max(t0, t1);
    return vec2(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

float Hash(vec2 p)
{
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

// Trikubna B-spline interpolacija sa 8 trilinearnih uzoraka (Sigg i Hadwiger, GPU Gems 2, pogl. 20).
// Glatka (C2) izmedju celija, pa se ne vide "kockice" mreze kao kod trilinearne.
vec2 SampleTricubic(vec3 p)
{
    vec3 g = p * uN - 0.5;
    vec3 i = floor(g);
    vec3 f = g - i;
    vec3 f2 = f * f, f3 = f2 * f;
    vec3 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    vec3 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    vec3 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    vec3 w3 = f3 / 6.0;
    vec3 g0 = w0 + w1;
    vec3 g1 = w2 + w3;
    vec3 h0 = (i - 0.5 + w1 / g0) / uN;   // (i - 1 + w1/g0 + 0.5) / N
    vec3 h1 = (i + 1.5 + w3 / g1) / uN;   // (i + 1 + w3/g1 + 0.5) / N

    vec2 t000 = texture(uField, vec3(h0.x, h0.y, h0.z)).rg;
    vec2 t100 = texture(uField, vec3(h1.x, h0.y, h0.z)).rg;
    vec2 t010 = texture(uField, vec3(h0.x, h1.y, h0.z)).rg;
    vec2 t110 = texture(uField, vec3(h1.x, h1.y, h0.z)).rg;
    vec2 t001 = texture(uField, vec3(h0.x, h0.y, h1.z)).rg;
    vec2 t101 = texture(uField, vec3(h1.x, h0.y, h1.z)).rg;
    vec2 t011 = texture(uField, vec3(h0.x, h1.y, h1.z)).rg;
    vec2 t111 = texture(uField, vec3(h1.x, h1.y, h1.z)).rg;

    vec2 z0 = g0.y * (g0.x * t000 + g1.x * t100) + g1.y * (g0.x * t010 + g1.x * t110);
    vec2 z1 = g0.y * (g0.x * t001 + g1.x * t101) + g1.y * (g0.x * t011 + g1.x * t111);
    return g0.z * z0 + g1.z * z1;
}

vec4 Lut(float x, float row)
{
    return texture(uLut, vec2(clamp(x, 0.0, 1.0) * (255.0 / 256.0) + 0.5 / 256.0, row));
}

// Ekstinkcija [1/m] iz prozirnosti a koja vazi za duzinu uUnitDist.
float Sigma(float a)
{
    return -log(1.0 - a) / uUnitDist;
}

// Prozirnost prema svjetlu (samosjena), nekoliko koraka do izlaska iz domene; trilinearno (dovoljno za sjenu).
// Sjenu na dim baca samo dim: voksel prepreke bi dao kockastu sjenu ("stepenice") na tankim slojevima boje.
float LightTransmittance(vec3 p)
{
    if (uShadowSteps <= 0) return 1.0;
    float tExit = BoxHit(p, uToLight).y;
    float dt = tExit / float(uShadowSteps);
    float od = 0.0;
    for (int i = 0; i < uShadowSteps; ++i) {
        vec3 q = p + uToLight * (dt * (float(i) + 0.5));
        od += Sigma(Lut(texture(uField, q).r, 0.25).a) * dt;
    }
    return exp(-od);
}

void main()
{
    vec3 rd = normalize(vSimPos - uCamSim);
    vec2 hit = BoxHit(uCamSim, rd);
    float tStart = max(hit.x, 0.0);
    float tEnd = hit.y;
    // Zraka staje na geometriji scene (model, prepreka, pod): glatka ivica po povrsini modela.
    if (uHaveDepth == 1) {
        float d = texelFetch(uDepth, ivec2(gl_FragCoord.xy - uViewport.xy), 0).r;
        if (d < 1.0) {
            vec2 ndc = (gl_FragCoord.xy - uViewport.xy) / uViewport.zw * 2.0 - 1.0;
            vec4 w = uInvViewProj * vec4(ndc, d * 2.0 - 1.0, 1.0);
            vec3 ps = (uWorldToSim * vec4(w.xyz / w.w, 1.0)).xyz;
            tEnd = min(tEnd, dot(ps - uCamSim, rd));
        }
    }
    if (tEnd <= tStart) discard;

    float dt = uStep;
    // Pomak pocetka po pikselu uklanja pruge od koraka.
    float t = tStart + dt * Hash(gl_FragCoord.xy);

    vec3 color = vec3(0.0);
    float T = 1.0;

    // Povrsina vode: presjek zrake sa ravni z = nivo (unutar domene i ispred geometrije).
    float tSurf = -1.0;
    if (uWater == 1 && abs(rd.z) > 1e-6) {
        float ts = (uWaterLevel - uCamSim.z) / rd.z;
        if (ts >= tStart && ts <= tEnd) tSurf = ts;
    }
    // Odsjaj svjetla na povrsini (normala +z) i malo jaci odsjaj pod kosim uglom (Fresnel).
    vec3 h = normalize(uToLight - rd);
    float spec = pow(max(h.z, 0.0), 80.0);
    float fresnel = 0.25 + 0.75 * pow(1.0 - abs(rd.z), 5.0);
    vec3 surfRgb = uSurfaceColor * (0.5 + 0.4 * max(uToLight.z, 0.0)) + uLightColor * spec;
    float surfA = clamp(uSurfaceAlpha * (0.6 + fresnel), 0.0, 0.9);

    // Voda nije magla (gustina po duzini puta), nego kao u vieweru kocka sa prozirnim licima: jedan sloj stalne
    // prozirnosti gdje zraka ulazi kroz zid vode i jedan gdje izlazi kroz zadnji zid ili dno. Zato je voda jednako
    // obojena do samih ivica posude. Povrsina (z = nivo) je poseban sloj (tSurf).
    float tWin = -1.0, tWout = -1.0;
    vec3 wallRgb = uWaterColor * (0.55 + 0.35 * max(uToLight.z, 0.0));
    float aIn = 0.0, aOut = 0.0;
    if (uWater == 1) {
        vec3 lo = vec3(0.0), hi = vec3(1.0, 1.0, uWaterLevel);
        vec3 inv = 1.0 / rd;
        vec3 t0 = (lo - uCamSim) * inv, t1 = (hi - uCamSim) * inv;
        vec3 tmin = min(t0, t1), tmax = max(t0, t1);
        float wIn = max(max(tmin.x, tmin.y), tmin.z), wOut = min(min(tmax.x, tmax.y), tmax.z);
        if (wOut > wIn) {
            // ulaz: samo ako je kamera van vode i ulaz nije kroz povrsinu (nju crta tSurf)
            vec3 pin = uCamSim + rd * wIn;
            if (wIn >= tStart && wIn <= tEnd && pin.z < uWaterLevel - 1e-4) {
                tWin = wIn;
                // ugao prema zidu: pod kosim uglom zid je malo jaci (Fresnel)
                vec3 nAbs = abs(rd) * vec3(equal(tmin, vec3(wIn)));
                aIn = clamp(uWallAlpha * (1.0 + 0.8 * pow(1.0 - max(max(nAbs.x, nAbs.y), nAbs.z), 4.0)), 0.0, 0.9);
            }
            vec3 pout = uCamSim + rd * wOut;
            if (wOut >= tStart && wOut <= tEnd + 1e-4 && pout.z < uWaterLevel - 1e-4) {
                tWout = wOut;
                aOut = uWallAlpha;
            }
        }
    }

    for (int i = 0; i < 8192 && t < tEnd && T > 0.005; ++i, t += dt) {
        vec3 p = uCamSim + rd * t;
        if (tSurf >= 0.0 && t >= tSurf) {
            color += T * surfA * surfRgb;
            T *= 1.0 - surfA;
            tSurf = -1.0;
        }
        if (tWin >= 0.0 && t >= tWin) {
            color += T * aIn * wallRgb;
            T *= 1.0 - aIn;
            tWin = -1.0;
        }
        // Bez depth kopije: zaustavi na cvrstim celijama (voksel prepreke).
        if (uHaveDepth == 0 && texture(uSolid, p).r > 0.5) break;
        // Prazan prostor: jeftin trilinearni uzorak (B-spline je unutar raspona susjeda, pa 0 svuda oko = 0).
        vec2 ct = texture(uField, p).rg;
        if (ct.r < 0.001 && uSmooth == 0) continue;
        if (uSmooth == 1) {
            if (ct.r < 0.0005 && texture(uField, p + vec3(1.5 / uN)).r < 0.0005 &&
                texture(uField, p - vec3(1.5 / uN)).r < 0.0005) continue;
            ct = SampleTricubic(p);
        }
        float c = max(ct.r, 0.0);

        float f = 0.0;
        if (uFire == 1) f = smoothstep(uFireStart, uFireFull, max(ct.g, 0.0) / (c + 0.02) / uFireRatio);
        vec4 smoke = Lut(c * (1.0 - f), 0.25);
        vec4 fire = Lut(c * f, 0.75);
        float sigS = Sigma(smoke.a);
        float sigF = uFire == 1 ? Sigma(fire.a) : 0.0;
        float sig = sigS + sigF;
        if (sig <= 0.0) continue;

        vec3 smokeRgb = smoke.rgb;
        if (uShade == 1) smokeRgb *= uAmbient + uDiffuse * uLightColor * LightTransmittance(p);
        vec3 fireRgb = fire.rgb * uFireIntensity;

        float a = 1.0 - exp(-sig * dt);
        color += T * a * (sigS * smokeRgb + sigF * fireRgb) / sig;
        T *= 1.0 - a;
    }

    // slojevi iza zadnjeg koraka (redom: ulaz, povrsina, izlaz)
    if (tWin >= 0.0) {
        color += T * aIn * wallRgb;
        T *= 1.0 - aIn;
    }
    if (tSurf >= 0.0) {
        color += T * surfA * surfRgb;
        T *= 1.0 - surfA;
    }
    if (tWout >= 0.0) {
        color += T * aOut * wallRgb;
        T *= 1.0 - aOut;
    }
    if (T > 0.999) discard;
    FragColor = vec4(color, 1.0 - T);
}
