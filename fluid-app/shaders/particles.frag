// Crveno krvno zrnce: disk sa udubljenjem u sredini (bikonkavan), osvijetljen kao kuglica; rijetka bijela zrnca.
in float vSeed;

uniform vec3 uColor;

out vec4 FragColor;

void main()
{
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    vec3 n = normalize(vec3(q.x, -q.y, 0.6 * sqrt(1.0 - r2)));
    vec3 l = normalize(vec3(-0.35, 0.65, 0.68));
    float diff = max(dot(n, l), 0.0);
    float spec = pow(max(dot(reflect(-l, n), vec3(0.0, 0.0, 1.0)), 0.0), 24.0);
    bool white = vSeed > 0.985;
    vec3 base = white ? vec3(0.85, 0.84, 0.80) : uColor * (0.8 + 0.4 * fract(vSeed * 7.31));
    float dimple = white ? 1.0 : 1.0 - 0.45 * exp(-r2 * 5.0);   // tamnija sredina (udubljenje)
    float rim = smoothstep(1.0, 0.82, r2);                      // tamniji rub (debljina diska)
    vec3 c = base * (0.30 + 0.85 * diff) * dimple * (0.55 + 0.45 * rim) + 0.25 * spec;
    FragColor = vec4(c, 1.0);
}
