// Cestica niti dima (S16): tacka u prostoru simulacije, velicina kao kuglica poluprecnika aInfo.x [m].
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aInfo;   // poluprecnik [m], prozirnost

uniform mat4  uMVP;
uniform mat4  uModelView;
uniform float uPxPerUnit;
uniform float uWorldScale;

out float vAlpha;

void main()
{
    vec4 p = vec4(aPos, 1.0);
    gl_Position = uMVP * p;
    float dist = max(0.02, -(uModelView * p).z);
    float px = 2.0 * aInfo.x * uWorldScale * uPxPerUnit / dist;
    gl_PointSize = clamp(px, 1.0, 64.0);
    // tacka manja od piksela: prozirnija (ista kolicina dima)
    vAlpha = aInfo.y * min(1.0, px * px);
}
