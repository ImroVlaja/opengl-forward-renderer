// Ivice domene i linija nivoa vode.
// Ivica je "zadnja" ako su sva lica kocke na kojima lezi okrenuta od kamere: takve se crtaju prije dima (dim ispred
// ih prekrije), a ostale (prednje i obris) poslije dima. uPass: 0 = samo zadnje, 1 = samo prednje.
in vec3 vSimPos;
uniform vec4 uColor;
uniform vec3 uCamSim;
uniform int  uPass;
out vec4 FragColor;

void main()
{
    const float e = 1e-4;
    bool anyFront = false;
    for (int i = 0; i < 3; ++i) {
        if (vSimPos[i] < e && uCamSim[i] < 0.0) anyFront = true;
        if (vSimPos[i] > 1.0 - e && uCamSim[i] > 1.0) anyFront = true;
    }
    if (anyFront != (uPass == 1)) discard;
    FragColor = uColor;
}
