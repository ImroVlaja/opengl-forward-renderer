// Presjek (ravan y = konst. u prostoru simulacije), tekstura u koordinatama (x, z).
layout(location = 0) in vec3 aPos;

uniform mat4 uMVP;

out vec2 vUV;

void main()
{
    vUV = aPos.xz;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
