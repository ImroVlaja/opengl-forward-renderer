// Mekana siva mrlja dima (gaussovski rub).
in float vAlpha;

out vec4 FragColor;

void main()
{
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    float a = vAlpha * exp(-3.0 * r2);
    FragColor = vec4(vec3(0.55, 0.55, 0.58), a);
}
