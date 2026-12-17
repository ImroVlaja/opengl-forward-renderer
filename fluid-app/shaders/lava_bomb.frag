// Komad uzarene lave: svijetlo jezgro, tamnija kora na rubu; hladniji komad je tamnocrven pa skoro crn.
in float vHeat;

uniform float uBrightness;

out vec4 FragColor;

void main()
{
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    float h = clamp(vHeat, 0.0, 1.0);
    float core = mix(1.0, 0.55, r2);
    vec3 hot = mix(vec3(0.4, 0.03, 0.0), vec3(3.2, 0.9, 0.12), smoothstep(0.1, 0.6, h));
    hot = mix(hot, vec3(6.0, 3.0, 0.9), smoothstep(0.75, 1.0, h));
    vec3 c = vec3(0.03, 0.025, 0.02) + hot * h * core * uBrightness;
    FragColor = vec4(c, 1.0);
}
