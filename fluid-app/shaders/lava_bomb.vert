// Vulkanska bomba (S15): tacka u prostoru simulacije, velicina kao kuglica poluprecnika aInfo.y [m].
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aInfo;   // toplota 0..1, poluprecnik [m]

uniform mat4  uMVP;
uniform mat4  uModelView;
uniform float uPxPerUnit;
uniform float uWorldScale;

out float vHeat;

void main()
{
    vec4 p = vec4(aPos, 1.0);
    gl_Position = uMVP * p;
    float dist = max(0.02, -(uModelView * p).z);
    gl_PointSize = clamp(2.0 * aInfo.y * uWorldScale * uPxPerUnit / dist, 1.5, 48.0);
    vHeat = aInfo.x;
}
