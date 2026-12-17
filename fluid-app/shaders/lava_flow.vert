// Rijeka lave (S15): traka po padini vulkana; atributi su u prostoru simulacije.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aFlow;    // s duz rijeke [m], poprecno -1..1
layout(location = 2) in vec3 aFront;   // vrijeme dolaska cela [s], d(vrijeme)/ds, broj rijeke

uniform mat4 uMVP;

out vec2  vFlow;
out float vReach;
out float vDTds;
flat out float vRiver;

void main()
{
    gl_Position = uMVP * vec4(aPos, 1.0);
    vFlow = aFlow;
    vReach = aFront.x;
    vDTds = aFront.y;
    vRiver = aFront.z;
}
