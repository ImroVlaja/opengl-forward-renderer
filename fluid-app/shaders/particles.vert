// Cestice krvi (S18): tacke u prostoru simulacije; velicina na ekranu je kao kod kuglice poluprecnika uRadius
// (u jedinicama svijeta) na udaljenosti od kamere.
layout(location = 0) in vec3 aPos;
layout(location = 1) in float aSeed;   // 0..1: razlika u boji i velicini medju cesticama

uniform mat4  uMVP;
uniform mat4  uModelView;
uniform float uPxPerUnit;   // piksela po jedinici svijeta na udaljenosti 1 (proj[1][1] * visina / 2)
uniform float uRadius;      // poluprecnik u jedinicama svijeta

out float vSeed;

void main()
{
    vec4 p = vec4(aPos, 1.0);
    gl_Position = uMVP * p;
    float dist = max(0.02, -(uModelView * p).z);
    float r = uRadius * (aSeed > 0.985 ? 1.6 : 1.0);   // ponekad bijelo krvno zrnce (vece)
    gl_PointSize = clamp(2.0 * r * uPxPerUnit / dist, 1.5, 96.0);
    vSeed = aSeed;
}
