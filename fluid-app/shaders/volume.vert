// Kocka domene u prostoru simulacije [0,1]^3; uMVP = proj * view * model (model: simulacija -> svijet).
layout(location = 0) in vec3 aPos;

uniform mat4 uMVP;

out vec3 vSimPos;

void main()
{
    vSimPos = aPos;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
