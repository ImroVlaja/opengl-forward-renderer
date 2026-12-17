// Plamen svijece (S16): traka okrenuta prema kameri, polozaj vec izracunat na CPU-u (prostor simulacije).
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aInfo;   // u (-1..1 poprecno), v (0 dno .. 1 vrh), jacina, faza

uniform mat4 uMVP;

out vec2  vUV;
out float vStrength;
out float vPhase;

void main()
{
    gl_Position = uMVP * vec4(aPos, 1.0);
    vUV = aInfo.xy;
    vStrength = aInfo.z;
    vPhase = aInfo.w;
}
