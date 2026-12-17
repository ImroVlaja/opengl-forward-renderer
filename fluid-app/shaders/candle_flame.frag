// Oblik plamena svijece: kapljica (zaobljeno dno, najsira u donjoj trecini, uzan vrh). Uz fitilj tamnija jezgra i
// plavo dno, tijelo zuto-bijelo prema narandzastom rubu, vrh narandzast i slabiji. Boja je HDR i dodaje se (blend
// ONE, ONE), pa plamen svijetli i daje bloom.
in vec2  vUV;
in float vStrength;
in float vPhase;

uniform float uTime;

out vec4 FragColor;

void main()
{
    float y = vUV.y;
    // sitno talasanje ivice, jace prema vrhu
    float x = vUV.x + 0.07 * sin(11.0 * uTime + 6.0 * y + vPhase * 3.0) * y * y;
    float w = 1.9 * sqrt(max(y + 0.06, 0.0)) * pow(max(1.0 - y, 0.0), 0.85);
    float d = abs(x) / max(w, 1e-4);
    if (d > 1.0 || y > 1.0) discard;
    float edge = smoothstep(1.0, 0.72, d);

    vec3 rim  = vec3(1.7, 0.42, 0.05);    // narandzast rub
    vec3 body = vec3(2.8, 1.25, 0.28);    // zuto-narandzasto tijelo
    vec3 core = vec3(3.6, 2.5, 1.05);     // svijetlo zuta sredina
    vec3 c = mix(rim, body, smoothstep(1.0, 0.45, d));
    c = mix(c, core, smoothstep(0.6, 0.0, d) * smoothstep(0.8, 0.3, y));
    c *= mix(1.0, 0.55, smoothstep(0.55, 1.0, y));                             // vrh slabiji
    c *= 1.0 - 0.6 * smoothstep(0.45, 0.0, d) * smoothstep(0.32, 0.06, y);     // tamnija jezgra uz fitilj
    float blue = smoothstep(0.2, 0.0, y) * smoothstep(0.2, 0.8, d);
    c = mix(c, vec3(0.10, 0.22, 1.1), blue);                                   // plavo dno
    c *= smoothstep(-0.06, 0.03, y);                                           // dno se gubi uz fitilj

    FragColor = vec4(c * edge * vStrength, 1.0);
}
