#include <GL/glut.h>
#include <GL/glu.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <vector>

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

typedef unsigned char u8;
static const float PI = 3.14159265358979f;

//---------------------------------------------------------------------
//  Small math helpers
//---------------------------------------------------------------------
struct V3  { float x, y, z; };
struct Col { float r, g, b; };

static inline V3  v3(float x, float y, float z) { V3 v; v.x = x; v.y = y; v.z = z; return v; }
static inline Col C(float r, float g, float b)  { Col c; c.r = r; c.g = g; c.b = b; return c; }
static inline float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }
static inline float lerpf(float a, float b, float t)  { return a + (b - a) * t; }
static inline float mx(float a, float b) { return a > b ? a : b; }
static inline float mn(float a, float b) { return a < b ? a : b; }
static inline float sstep(float e0, float e1, float x)
{
    float t = clampf((x - e0) / (e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}
static inline Col mixc(Col a, Col b, float t) { return C(lerpf(a.r, b.r, t), lerpf(a.g, b.g, t), lerpf(a.b, b.b, t)); }
static inline Col mulc(Col a, float k)        { return C(a.r * k, a.g * k, a.b * k); }
static inline Col addc(Col a, Col b)          { return C(a.r + b.r, a.g + b.g, a.b + b.b); }
static inline float wrapf(float v, float s)   { return v - s * floorf(v / s); }

static unsigned rngState = 12345u;
static float frand() { rngState = rngState * 1664525u + 1013904223u; return ((rngState >> 8) & 0xFFFF) / 65535.0f; }
static float frange(float a, float b) { return a + (b - a) * frand(); }

static float hash2i(int x, int y)
{
    unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return (h & 0xFFFFFF) / 16777215.0f;
}
static float vnoise(float x, float y)
{
    int xi = (int)floorf(x), yi = (int)floorf(y);
    float fx = x - xi, fy = y - yi;
    float u = fx * fx * (3.f - 2.f * fx), v = fy * fy * (3.f - 2.f * fy);
    float a = hash2i(xi, yi), b = hash2i(xi + 1, yi), c = hash2i(xi, yi + 1), d = hash2i(xi + 1, yi + 1);
    return lerpf(lerpf(a, b, u), lerpf(c, d, u), v);
}
static float fbm(float x, float y, int oct)
{
    float s = 0, a = 0.5f, n = 0;
    for (int i = 0; i < oct; i++) { s += a * vnoise(x, y); n += a; x *= 2.03f; y *= 2.03f; a *= 0.5f; }
    return s / n;
}
static float ridgeN(float x, float y, int oct)
{
    float s = 0, a = 0.5f, n = 0;
    for (int i = 0; i < oct; i++)
    {
        float v = 1.f - fabsf(2.f * vnoise(x, y) - 1.f);
        v *= v; s += a * v; n += a; x *= 2.1f; y *= 2.1f; a *= 0.5f;
    }
    return s / n;
}

//---------------------------------------------------------------------
//  Global state
//---------------------------------------------------------------------
static int    winW = 1280, winH = 720;
static bool   keys[256];
static bool   shiftHeld = false;
static double simT = 0.0;                  // simulation seconds
static float  fpsSmooth = 60.f;
static int    lastMs = 0;

// camera
static float camX = -60.f, camY = 32.f, camZ = 120.f, yaw = 0.46f, pitch = -0.22f;
static float baseSpeed = 35.f;
static V3 camF, camR, camU;

// time of day (hours)
static float tod = 9.5f;
static float todRate = 0.10f;              // hours per real second  (24h = 4 min)
static bool  timePaused = false;

// seasons
struct Season
{
    float gr, gg, gb;          // ground colour
    float lr, lg, lb;          // leaf colour
    float wr, wg, wb, wa;      // water colour + alpha
    float leaf, snow, rain, snowfall, fogD, overcast, sun, cloud, flow, wind, wet;
};
static Season SPRESET[3] =
{
    // SUMMER
    { 0.33f, 0.58f, 0.19f,   0.20f, 0.55f, 0.14f,   0.10f, 0.42f, 0.62f, 0.80f,
      1.f, 0.f, 0.f, 0.f, 0.0016f, 0.f, 1.00f, 0.30f, 1.0f, 0.45f, 0.f },
    // RAINY
    { 0.16f, 0.38f, 0.15f,   0.10f, 0.32f, 0.12f,   0.30f, 0.34f, 0.30f, 0.88f,
      1.f, 0.f, 1.f, 0.f, 0.0034f, 0.92f, 0.30f, 1.00f, 1.9f, 0.95f, 1.f },
    // WINTER
    { 0.90f, 0.93f, 0.98f,   0.45f, 0.40f, 0.35f,   0.62f, 0.78f, 0.90f, 0.92f,
      0.f, 1.f, 0.f, 1.f, 0.0030f, 0.55f, 0.70f, 0.65f, 0.22f, 0.35f, 0.f }
};
static Season S = SPRESET[0];
static int    season = 0;
static const char* SEASON_NAME[3] = { "Summer", "Rainy", "Winter" };
static bool   autoSeason = false;
static float  autoTimer = 0.f;

// effective (dynamic) weather
static float effRain = 0, effSnow = 0, effCloud = 0, effOver = 0, effWind = 0, effSun = 1;
static float flash = 0.f, nextBolt = 4.f, secondBolt = -1.f;
static float wTime = 0.f;

// sky / light results
static V3  sunDir = { 0, 1, 0 };
static float sunH = 1.f, dayAmt = 1.f, nightAmt = 0.f, lampOn = 0.f;
static Col skyH, skyZ;
static float lightAmb[4], lightDif[4];
static V3  lightDir = { 0, 1, 0 };

static float waterScroll = 0.f;
static bool  showHelp = true;
static bool  fullscreen = false;
static char  toast[96] = "";
static float toastT = 0.f;

static int mouseX = 0, mouseY = 0, lastMX = 0, lastMY = 0;
static bool dragLook = false;

//---------------------------------------------------------------------
//  World definition: terrain, water
//---------------------------------------------------------------------
static const float HALF = 400.f;
static const int   GN   = 200;
static const float RIVER_HW  = 6.f;
static const float STREAM_HW = 1.6f;
static const float BANK      = 3.f;
static const float POND_X = -16.f, POND_Z = 26.f, POND_R = 6.f;

static float riverZ(float x)   { return -34.f + 5.f * sinf(x * 0.025f + 1.f); }
static float streamAX(float z) { return -16.f + 1.5f * sinf(z * 0.08f); }
static float streamBX(float z) { return 105.f + 4.f * sinf(z * 0.05f); }

static float baseHeight(float x, float z)
{
    float r = sqrtf(x * x + z * z);
    float m = sstep(170.f, 380.f, r);
    float hillAmt = sstep(150.f, 260.f, r);
    float h = 0.f;
    if (hillAmt > 0.f) h += (fbm(x * 0.012f + 5.f, z * 0.012f + 9.f, 3) - 0.3f) * 14.f * hillAmt;
    if (m > 0.f)
    {
        float mm = powf(m, 1.25f);
        float rid = ridgeN(x * 0.0065f + 3.1f, z * 0.0065f + 7.7f, 5);
        float north = 1.f + 0.45f * sstep(-50.f, 250.f, z);
        h += mm * (20.f + 95.f * rid) * north;
        h += mm * (fbm(x * 0.05f, z * 0.05f, 3) - 0.5f) * 10.f;
    }
    return h;
}
static float carve(float h, float d, float hw, float surf, float fade)
{
    float f = (1.f - sstep(hw, hw + BANK, d)) * fade;
    if (f <= 0.f) return h;
    float bed = surf - 1.4f;
    return h + (bed - h) * f;
}
static float terrainH(float x, float z)
{
    float h = baseHeight(x, z);
    {   // river
        float cz = riverZ(x), d = fabsf(z - cz);
        if (d < RIVER_HW + BANK)
        {
            float fade = 1.f - sstep(200.f, 235.f, fabsf(x));
            if (fade > 0.f) h = carve(h, d, RIVER_HW, baseHeight(x, cz) - 0.30f, fade);
        }
    }
    if (z > 20.f && z < 230.f)
    {   // stream A (north, west of road) flows into the pond
        float cx = streamAX(z), d = fabsf(x - cx);
        if (d < STREAM_HW + BANK)
        {
            float fade = sstep(26.f, 32.f, z) * (1.f - sstep(175.f, 205.f, z));
            if (fade > 0.f) h = carve(h, d, STREAM_HW, baseHeight(cx, z) - 0.32f, fade);
        }
    }
    if (z > -45.f && z < 230.f)
    {   // stream B (east) flows into the river
        float cx = streamBX(z), d = fabsf(x - cx);
        if (d < STREAM_HW + BANK)
        {
            float fade = sstep(-40.f, -30.f, z) * (1.f - sstep(175.f, 205.f, z));
            if (fade > 0.f) h = carve(h, d, STREAM_HW, baseHeight(cx, z) - 0.32f, fade);
        }
    }
    {   // pond
        float dx = x - POND_X, dz = z - POND_Z, d = sqrtf(dx * dx + dz * dz);
        if (d < POND_R + BANK) h = carve(h, d, POND_R, -0.30f, 1.f);
    }
    return h;
}

// terrain mesh
static std::vector<float>    tpos, tnor, tcol, ttex, theight, tvar;
static std::vector<unsigned> tidx;

static void buildTerrain()
{
    int N = GN + 1, V = N * N;
    float cell = 2.f * HALF / GN;
    tpos.resize(V * 3); tnor.resize(V * 3); tcol.resize(V * 3); ttex.resize(V * 2);
    theight.resize(V); tvar.resize(V);
    for (int j = 0; j < N; j++)
        for (int i = 0; i < N; i++)
        {
            float x = -HALF + i * cell, z = -HALF + j * cell;
            int k = j * N + i;
            float h = terrainH(x, z);
            theight[k] = h;
            tpos[k * 3] = x; tpos[k * 3 + 1] = h; tpos[k * 3 + 2] = z;
            ttex[k * 2] = x / 7.f; ttex[k * 2 + 1] = z / 7.f;
            tvar[k] = fbm(x * 0.03f + 11.f, z * 0.03f + 4.f, 3);
        }
    for (int j = 0; j < N; j++)
        for (int i = 0; i < N; i++)
        {
            int k = j * N + i;
            float hl = theight[j * N + (i > 0 ? i - 1 : i)];
            float hr = theight[j * N + (i < N - 1 ? i + 1 : i)];
            float hd = theight[(j > 0 ? j - 1 : j) * N + i];
            float hu = theight[(j < N - 1 ? j + 1 : j) * N + i];
            float nx = (hl - hr) / (2.f * cell), nz = (hd - hu) / (2.f * cell);
            float l = sqrtf(nx * nx + 1.f + nz * nz);
            tnor[k * 3] = nx / l; tnor[k * 3 + 1] = 1.f / l; tnor[k * 3 + 2] = nz / l;
        }
    tidx.clear();
    for (int j = 0; j < GN; j++)
        for (int i = 0; i < GN; i++)
        {
            unsigned v00 = j * N + i, v10 = v00 + 1, v01 = v00 + N, v11 = v01 + 1;
            tidx.push_back(v00); tidx.push_back(v01); tidx.push_back(v11);
            tidx.push_back(v00); tidx.push_back(v11); tidx.push_back(v10);
        }
}

static void updateTerrainColors()
{
    Col grass = C(S.gr, S.gg, S.gb);
    Col rock = C(0.46f, 0.43f, 0.40f), mud = C(0.38f, 0.30f, 0.20f), snowC = C(0.94f, 0.96f, 1.0f);
    float snowLine = lerpf(78.f, -5.f, S.snow);
    int V = (int)theight.size();
    for (int i = 0; i < V; i++)
    {
        float h = theight[i], ny = tnor[i * 3 + 1], v = tvar[i];
        Col c = mulc(grass, 0.80f + 0.45f * v);
        float forest = sstep(4.f, 20.f, h) * (1.f - sstep(45.f, 70.f, h));
        c = mixc(c, mulc(grass, 0.55f), forest * 0.6f * (1.f - S.snow));
        float rk = mx(sstep(0.88f, 0.66f, ny), sstep(32.f, 62.f, h)) * (1.f - 0.75f * S.snow);
        c = mixc(c, mulc(rock, 0.85f + 0.3f * v), rk);
        float mudAmt = sstep(0.25f, -0.7f, h) * (1.f - S.snow * 0.85f);
        c = mixc(c, mud, mudAmt);
        float sn = sstep(snowLine, snowLine + 22.f, h + (v - 0.5f) * 14.f) *
                   lerpf(sstep(0.55f, 0.8f, ny), 1.f, S.snow * 0.8f);
        c = mixc(c, snowC, sn);
        c = mulc(c, 1.f - 0.2f * S.wet);
        tcol[i * 3] = c.r; tcol[i * 3 + 1] = c.g; tcol[i * 3 + 2] = c.b;
    }
}

//---------------------------------------------------------------------
//  Textures (all generated procedurally - no image files needed)
//---------------------------------------------------------------------
enum { T_COBBLE, T_TILES, T_PLANKS, T_NOISE, T_WATER, T_CLOUD, T_GLOW, T_COUNT };
static GLuint tex[T_COUNT];

static void uploadTex(int id, int w, int h, const std::vector<u8>& d, bool clampEdge)
{
    glBindTexture(GL_TEXTURE_2D, tex[id]);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    gluBuild2DMipmaps(GL_TEXTURE_2D, 4, w, h, GL_RGBA, GL_UNSIGNED_BYTE, &d[0]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    GLint wr = clampEdge ? GL_CLAMP_TO_EDGE : GL_REPEAT;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wr);
}
static inline void putPx(std::vector<u8>& d, int N, int x, int y, float r, float g, float b, float a)
{
    int k = (y * N + x) * 4;
    d[k]     = (u8)(clampf(r, 0.f, 1.f) * 255.f);
    d[k + 1] = (u8)(clampf(g, 0.f, 1.f) * 255.f);
    d[k + 2] = (u8)(clampf(b, 0.f, 1.f) * 255.f);
    d[k + 3] = (u8)(clampf(a, 0.f, 1.f) * 255.f);
}

static void makeCobble()
{
    const int N = 256, G = 8, CS = N / G;
    float px[G][G], py[G][G];
    for (int j = 0; j < G; j++)
        for (int i = 0; i < G; i++)
        { px[j][i] = (i + 0.15f + 0.7f * frand()) * CS; py[j][i] = (j + 0.15f + 0.7f * frand()) * CS; }
    std::vector<u8> d(N * N * 4);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            float d1 = 1e9f, d2 = 1e9f; int id = 0;
            int cx = x / CS, cy = y / CS;
            for (int j = -1; j <= 1; j++)
                for (int i = -1; i <= 1; i++)
                {
                    int gx = cx + i, gy = cy + j;
                    int wx = ((gx % G) + G) % G, wy = ((gy % G) + G) % G;
                    float sx = px[wy][wx] + (gx - wx) * CS, sy = py[wy][wx] + (gy - wy) * CS;
                    float dx = x - sx, dy = y - sy, dd = sqrtf(dx * dx + dy * dy);
                    if (dd < d1) { d2 = d1; d1 = dd; id = wy * G + wx; }
                    else if (dd < d2) d2 = dd;
                }
            float t = sstep(1.0f, 4.5f, d2 - d1);
            float h = hash2i(id, 77), warm = hash2i(id, 91);
            float shade = 0.55f + 0.40f * h;
            float grain = 0.93f + 0.14f * vnoise(x * 0.7f, y * 0.7f);
            float r = lerpf(0.26f, shade * (0.97f + 0.06f * warm) * grain, t);
            float g = lerpf(0.25f, shade * grain, t);
            float b = lerpf(0.24f, shade * (1.0f - 0.06f * warm) * grain, t);
            putPx(d, N, x, y, r, g, b, 1.f);
        }
    uploadTex(T_COBBLE, N, N, d, false);
}
static void makeTiles()
{
    const int N = 128, BH = 16, BW = 32;
    std::vector<u8> d(N * N * 4);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            int row = y / BH, off = (row & 1) ? BW / 2 : 0;
            int xx = (x + off) % N;
            int bi = xx / BW, lx = xx % BW, ly = y % BH;
            bool mortar = (lx < 2 || ly < 2);
            float h = hash2i(bi + row * 7, row * 13 + 5);
            float v = mortar ? 0.93f : (0.62f + 0.26f * h) * (0.95f + 0.1f * vnoise(x * 0.5f, y * 0.5f));
            putPx(d, N, x, y, v, v, v, 1.f);
        }
    uploadTex(T_TILES, N, N, d, false);
}
static void makePlanks()
{
    const int N = 128, PW = 16;
    std::vector<u8> d(N * N * 4);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            int plank = x / PW, lx = x % PW;
            float shade = 0.72f + 0.25f * hash2i(plank, 3);
            float grain = 0.5f + 0.5f * sinf(y * 0.22f + plank * 3.1f + vnoise(x * 0.3f, y * 0.05f) * 6.f);
            float v = shade * (0.93f + 0.07f * grain);
            if (lx < 1 || lx > 14) v = 0.42f;
            putPx(d, N, x, y, v, v * 0.97f, v * 0.93f, 1.f);
        }
    uploadTex(T_PLANKS, N, N, d, false);
}
static float latNoise(int L, float u, float v)
{
    float x = u * L, y = v * L;
    int xi = (int)floorf(x), yi = (int)floorf(y);
    float fx = x - xi, fy = y - yi;
    fx = fx * fx * (3.f - 2.f * fx); fy = fy * fy * (3.f - 2.f * fy);
    int x0 = ((xi % L) + L) % L, y0 = ((yi % L) + L) % L, x1 = (x0 + 1) % L, y1 = (y0 + 1) % L;
    return lerpf(lerpf(hash2i(x0, y0), hash2i(x1, y0), fx), lerpf(hash2i(x0, y1), hash2i(x1, y1), fx), fy);
}
static void makeNoise()
{
    const int N = 128;
    std::vector<u8> d(N * N * 4);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            float u = x / (float)N, v = y / (float)N;
            float n = 0.5f * latNoise(8, u, v) + 0.3f * latNoise(16, u, v) + 0.2f * latNoise(32, u, v);
            float s = 0.72f + 0.28f * n;
            putPx(d, N, x, y, s, s, s, 1.f);
        }
    uploadTex(T_NOISE, N, N, d, false);
}
static void makeWater()
{
    const int N = 128;
    std::vector<u8> d(N * N * 4);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            float u = x / (float)N, v = y / (float)N, tp = 2.f * PI;
            float a = sinf(tp * (2 * u + 3 * v)) + sinf(tp * (3 * u - 2 * v) + 1.3f)
                    + 0.7f * sinf(tp * (1 * u + 5 * v) + 0.7f) + 0.5f * sinf(tp * (6 * u + 1 * v) + 2.1f);
            a /= 2.9f;
            float br = 0.80f + 0.14f * a;
            if (a > 0.65f) br += 0.14f;
            putPx(d, N, x, y, br, br, br, 0.84f + 0.12f * a);
        }
    uploadTex(T_WATER, N, N, d, false);
}
static void makeCloud()
{
    const int N = 128;
    std::vector<u8> d(N * N * 4);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            float dx = (x - 63.5f) / 64.f, dy = (y - 63.5f) / 64.f;
            float dd = sqrtf(dx * dx + dy * dy);
            float n = fbm(x * 0.06f + 3.f, y * 0.06f + 8.f, 4);
            float a = clampf(1.f - dd, 0.f, 1.f);
            a = a * a * (3.f - 2.f * a);
            a = clampf(a * (0.55f + 0.9f * n), 0.f, 1.f);
            float br = 0.92f + 0.08f * (1.f - n);
            putPx(d, N, x, y, br, br, br, a);
        }
    uploadTex(T_CLOUD, N, N, d, true);
}
static void makeGlow()
{
    const int N = 64;
    std::vector<u8> d(N * N * 4);
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
        {
            float dx = (x - 31.5f) / 32.f, dy = (y - 31.5f) / 32.f;
            float a = clampf(1.f - sqrtf(dx * dx + dy * dy), 0.f, 1.f);
            putPx(d, N, x, y, 1.f, 1.f, 1.f, a * a);
        }
    uploadTex(T_GLOW, N, N, d, true);
}
static void makeTextures()
{
    glGenTextures(T_COUNT, tex);
    rngState = 4242u;
    makeCobble(); makeTiles(); makePlanks(); makeNoise(); makeWater(); makeCloud(); makeGlow();
}
static void useTex(int id)
{
    if (id < 0) glDisable(GL_TEXTURE_2D);
    else { glEnable(GL_TEXTURE_2D); glBindTexture(GL_TEXTURE_2D, tex[id]); }
}

//---------------------------------------------------------------------
//  Geometry helpers
//---------------------------------------------------------------------
static void quadN(V3 a, V3 b, V3 c, V3 d, float tu, float tv)
{
    float e1x = b.x - a.x, e1y = b.y - a.y, e1z = b.z - a.z;
    float e2x = d.x - a.x, e2y = d.y - a.y, e2z = d.z - a.z;
    float nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    float l = sqrtf(nx * nx + ny * ny + nz * nz);
    if (l < 1e-6f) { nx = 0; ny = 1; nz = 0; l = 1; }
    glNormal3f(nx / l, ny / l, nz / l);
    glBegin(GL_QUADS);
    glTexCoord2f(0, 0);   glVertex3f(a.x, a.y, a.z);
    glTexCoord2f(tu, 0);  glVertex3f(b.x, b.y, b.z);
    glTexCoord2f(tu, tv); glVertex3f(c.x, c.y, c.z);
    glTexCoord2f(0, tv);  glVertex3f(d.x, d.y, d.z);
    glEnd();
}
static void texBox(float x0, float y0, float z0, float x1, float y1, float z1, float sc, bool bottom = false)
{
    float dx = (x1 - x0) / sc, dy = (y1 - y0) / sc, dz = (z1 - z0) / sc;
    quadN(v3(x0, y0, z1), v3(x1, y0, z1), v3(x1, y1, z1), v3(x0, y1, z1), dx, dy);
    quadN(v3(x1, y0, z0), v3(x0, y0, z0), v3(x0, y1, z0), v3(x1, y1, z0), dx, dy);
    quadN(v3(x1, y0, z1), v3(x1, y0, z0), v3(x1, y1, z0), v3(x1, y1, z1), dz, dy);
    quadN(v3(x0, y0, z0), v3(x0, y0, z1), v3(x0, y1, z1), v3(x0, y1, z0), dz, dy);
    quadN(v3(x0, y1, z1), v3(x1, y1, z1), v3(x1, y1, z0), v3(x0, y1, z0), dx, dz);
    if (bottom) quadN(v3(x0, y0, z0), v3(x1, y0, z0), v3(x1, y0, z1), v3(x0, y0, z1), dx, dz);
}
static void setCol(Col c) { glColor3f(c.r, c.g, c.b); }

//---------------------------------------------------------------------
//  Scene data
//---------------------------------------------------------------------
struct RoadSeg { float x0, z0, x1, z1, w; };
static std::vector<RoadSeg> roads;
struct Bridge { float cx, cz; int axis; float len, width; };
static std::vector<Bridge> bridges;

static void addRoad(float x0, float z0, float x1, float z1, float w)
{
    RoadSeg r; r.x0 = x0; r.z0 = z0; r.x1 = x1; r.z1 = z1; r.w = w; roads.push_back(r);
}
static void addBridge(float cx, float cz, int axis, float len, float width)
{
    Bridge b; b.cx = cx; b.cz = cz; b.axis = axis; b.len = len; b.width = width; bridges.push_back(b);
}
static void buildRoads()
{
    roads.clear(); bridges.clear();
    // main east-west road (z = 0)
    float bx = streamBX(0.f);
    addRoad(-155, 0, -15, 0, 7);
    addRoad(15, 0, bx - 5.5f, 0, 7);
    addRoad(bx + 5.5f, 0, 155, 0, 7);
    addBridge(bx, 0, 0, 11.f, 7.6f);
    // main north-south road (x = 0) crossing the river on a bridge
    float rz = riverZ(0.f), edge = RIVER_HW + BANK;
    addRoad(0, 15, 0, 155, 7);
    addRoad(0, -15, 0, rz + edge - 0.5f, 7);
    addRoad(0, rz - edge + 0.5f, 0, -150, 7);
    addBridge(0, rz, 1, 2.f * edge + 1.f, 7.6f);
    // north lane (z = 45) crossing stream A
    float ax = streamAX(45.f);
    addRoad(-110, 45, ax - 6.f, 45, 5);
    addRoad(ax + 6.f, 45, 110, 45, 5);
    addBridge(ax, 45, 0, 12.f, 5.6f);
    // connectors
    addRoad(-60, 0, -60, 45, 5);
    addRoad(60, 0, 60, 45, 5);
}
static bool nearRoad(float x, float z, float margin)
{
    for (size_t i = 0; i < roads.size(); i++)
    {
        const RoadSeg& r = roads[i];
        float xa = mn(r.x0, r.x1), xb = mx(r.x0, r.x1), za = mn(r.z0, r.z1), zb = mx(r.z0, r.z1);
        float dx = mx(mx(xa - x, 0.f), x - xb), dz = mx(mx(za - z, 0.f), z - zb);
        if (sqrtf(dx * dx + dz * dz) < r.w * 0.5f + margin + 1.f) return true;
    }
    return false;
}

// ---- houses --------------------------------------------------------
struct House
{
    float x, z, rot, w, d, h;
    Col   wall; int wtex;       // 0 plaster, 1 brick, 2 wood, 3 stone
    int   roofT; Col roof; float rh;   // 0 gable, 1 hip, 2 pyramid, 3 shed, 4 gambrel
    int   chimney, porch, annex, floors, shut;   // annex: 0 none, 1 side wing, 2 corner tower
    Col   door;
    float litAt;
    float chx, chy, chz;        // world position of chimney top (smoke)
};
static House HOUSES[] =
{
 { -130,  12, 180,    9,   7, 3.6f, {0.85f,0.80f,0.70f}, 0, 0, {0.55f,0.22f,0.15f}, 2.4f, 1, 1, 0, 1, 1, {0.35f,0.18f,0.08f}, 0, 0,0,0 },
 { -108,  12, 180,   11,   8, 6.4f, {0.62f,0.30f,0.22f}, 1, 1, {0.25f,0.25f,0.28f}, 3.0f, 1, 0, 0, 2, 0, {0.15f,0.15f,0.20f}, 0, 0,0,0 },
 {  -86,  12, 180,    8,   7, 3.4f, {0.55f,0.40f,0.25f}, 2, 0, {0.65f,0.55f,0.25f}, 2.6f, 1, 1, 1, 1, 1, {0.20f,0.30f,0.15f}, 0, 0,0,0 },
 {  -42,  12, 180,   10,   8, 5.8f, {0.70f,0.68f,0.62f}, 3, 1, {0.30f,0.32f,0.36f}, 3.2f, 1, 0, 2, 2, 0, {0.30f,0.10f,0.10f}, 0, 0,0,0 },
 {   27,  12, 180,    8,   7, 3.8f, {0.80f,0.62f,0.45f}, 2, 3, {0.45f,0.28f,0.18f}, 1.8f, 1, 0, 1, 1, 0, {0.20f,0.20f,0.20f}, 0, 0,0,0 },
 {   44,  12, 180,    9,   8, 6.0f, {0.75f,0.45f,0.35f}, 1, 4, {0.35f,0.15f,0.12f}, 3.8f, 1, 1, 0, 2, 1, {0.10f,0.25f,0.35f}, 0, 0,0,0 },
 {   84,  12, 180,    9,   7, 3.6f, {0.70f,0.80f,0.85f}, 0, 0, {0.30f,0.30f,0.45f}, 2.6f, 1, 0, 0, 1, 1, {0.50f,0.30f,0.10f}, 0, 0,0,0 },
 { -130, -12,   0,    8,   7, 3.5f, {0.90f,0.85f,0.60f}, 0, 0, {0.20f,0.35f,0.20f}, 2.5f, 1, 1, 0, 1, 1, {0.50f,0.10f,0.10f}, 0, 0,0,0 },
 { -100, -12,   0,   11,   8, 6.2f, {0.55f,0.50f,0.48f}, 3, 1, {0.38f,0.33f,0.30f}, 3.0f, 1, 0, 0, 2, 0, {0.10f,0.10f,0.10f}, 0, 0,0,0 },
 {  -70, -12,   0,    7,   6, 3.0f, {0.60f,0.42f,0.30f}, 2, 3, {0.40f,0.30f,0.20f}, 1.5f, 0, 1, 0, 1, 1, {0.40f,0.25f,0.10f}, 0, 0,0,0 },
 {  -40, -12,   0,    9,   7, 3.8f, {0.85f,0.75f,0.70f}, 0, 0, {0.25f,0.25f,0.30f}, 2.8f, 1, 0, 1, 1, 1, {0.20f,0.40f,0.30f}, 0, 0,0,0 },
 {   40, -12,   0,   10,   8, 5.5f, {0.72f,0.35f,0.28f}, 1, 1, {0.22f,0.22f,0.25f}, 3.0f, 1, 1, 0, 2, 1, {0.15f,0.20f,0.30f}, 0, 0,0,0 },
 {   75, -12,   0,    8,   7, 3.5f, {0.80f,0.70f,0.50f}, 2, 2, {0.50f,0.40f,0.30f}, 3.0f, 0, 0, 0, 1, 0, {0.30f,0.20f,0.10f}, 0, 0,0,0 },
 {  125, -12,   0,    9,   7, 3.6f, {0.78f,0.78f,0.72f}, 0, 0, {0.30f,0.20f,0.15f}, 2.0f, 1, 1, 0, 1, 1, {0.20f,0.15f,0.10f}, 0, 0,0,0 },
 {  -90,  33,   0,    9,   7, 3.7f, {0.88f,0.80f,0.78f}, 0, 1, {0.55f,0.25f,0.20f}, 2.2f, 1, 1, 0, 1, 1, {0.25f,0.35f,0.20f}, 0, 0,0,0 },
 {   30,  33,   0,   10,   8, 6.0f, {0.50f,0.55f,0.62f}, 1, 4, {0.28f,0.28f,0.32f}, 3.6f, 1, 0, 1, 2, 0, {0.50f,0.25f,0.10f}, 0, 0,0,0 },
 {   88,  33,   0,    8,   7, 3.4f, {0.65f,0.50f,0.35f}, 2, 0, {0.25f,0.38f,0.25f}, 2.5f, 1, 1, 0, 1, 1, {0.45f,0.12f,0.12f}, 0, 0,0,0 },
 {  -85,  57, 180,   10,   8, 5.6f, {0.72f,0.64f,0.52f}, 3, 0, {0.40f,0.20f,0.14f}, 2.9f, 1, 1, 2, 2, 1, {0.20f,0.20f,0.28f}, 0, 0,0,0 },
 {  -35,  57, 180,    8,   6, 3.2f, {0.92f,0.88f,0.72f}, 0, 2, {0.60f,0.30f,0.15f}, 3.4f, 0, 1, 0, 1, 0, {0.20f,0.30f,0.40f}, 0, 0,0,0 },
 {   85,  57, 180,   11,   8, 6.4f, {0.68f,0.38f,0.30f}, 1, 1, {0.30f,0.30f,0.34f}, 3.2f, 1, 0, 1, 2, 1, {0.25f,0.15f,0.10f}, 0, 0,0,0 },
 {  -15, -72,  90,    9,   7, 3.6f, {0.80f,0.75f,0.60f}, 2, 0, {0.45f,0.25f,0.18f}, 2.4f, 1, 1, 0, 1, 1, {0.30f,0.40f,0.20f}, 0, 0,0,0 },
 {   15, -90, -90,    9,   7, 3.8f, {0.70f,0.72f,0.78f}, 0, 1, {0.22f,0.35f,0.30f}, 2.6f, 1, 0, 1, 1, 0, {0.45f,0.20f,0.10f}, 0, 0,0,0 }
};
static const int NHOUSE = sizeof(HOUSES) / sizeof(HOUSES[0]);

static void rotY(float rotDeg, float lx, float lz, float& wx, float& wz)
{
    float a = rotDeg * PI / 180.f, c = cosf(a), s = sinf(a);
    wx = c * lx + s * lz; wz = -s * lx + c * lz;
}
static void prepareHouses()
{
    for (int i = 0; i < NHOUSE; i++)
    {
        House& H = HOUSES[i];
        H.litAt = 0.25f + 0.65f * hash2i(i, 21);
        float cx = H.w * 0.28f, cz = -H.d * 0.18f;
        float top = H.h + H.rh + 1.1f;
        float wx, wz; rotY(H.rot, cx, cz, wx, wz);
        H.chx = H.x + wx; H.chy = top; H.chz = H.z + wz;
    }
}

// ---- trees ---------------------------------------------------------
struct Tree { float x, y, z, s, ph; int type; };
static std::vector<Tree> trees;

static bool freeSpot(float x, float z, float margin)
{
    for (int i = 0; i < NHOUSE; i++)
    {
        float dx = x - HOUSES[i].x, dz = z - HOUSES[i].z;
        if (dx * dx + dz * dz < (8.f + margin) * (8.f + margin)) return false;
    }
    if (nearRoad(x, z, margin + 1.f)) return false;
    if (fabsf(x) < 20.f + margin && fabsf(z) < 20.f + margin) return false;
    if (fabsf(x) < 240.f && fabsf(z - riverZ(x)) < RIVER_HW + BANK + margin + 1.f) return false;
    if (z > 15.f && fabsf(x - streamAX(z)) < STREAM_HW + BANK + margin + 1.f) return false;
    if (z > -45.f && fabsf(x - streamBX(z)) < STREAM_HW + BANK + margin + 1.f) return false;
    float dx = x - POND_X, dz = z - POND_Z;
    if (sqrtf(dx * dx + dz * dz) < POND_R + BANK + margin + 1.f) return false;
    return true;
}
static void buildTrees()
{
    trees.clear(); rngState = 777u;
    for (int tries = 0; tries < 4000 && trees.size() < 160; tries++)
    {
        float x = frange(-165.f, 165.f), z = frange(-150.f, 165.f);
        if (!freeSpot(x, z, 3.f)) continue;
        Tree t; t.x = x; t.z = z; t.y = terrainH(x, z); t.s = frange(0.9f, 1.5f); t.ph = frand();
        t.type = (frand() < 0.45f) ? 1 : 0;
        trees.push_back(t);
    }
    for (int tries = 0; tries < 9000 && trees.size() < 700; tries++)
    {
        float ang = frange(0.f, 2.f * PI), r = frange(150.f, 345.f);
        float x = cosf(ang) * r, z = sinf(ang) * r;
        if (fabsf(x) > 385.f || fabsf(z) > 385.f) continue;
        float h = terrainH(x, z);
        if (frand() > 1.f - h / 80.f && h > 1.f) continue;
        if (h > 78.f) continue;
        if (!freeSpot(x, z, 3.f)) continue;
        Tree t; t.x = x; t.z = z; t.y = h; t.s = frange(1.3f, 2.5f); t.ph = frand();
        t.type = (frand() < 0.85f) ? 1 : 0;
        trees.push_back(t);
    }
}

// ---- market stalls, lamps, walkers --------------------------------
struct Stall { float x, z, rot; Col a, b; int goods; };
static Stall STALLS[] =
{
    { -10.5f,  11.f, 180, {0.85f,0.15f,0.15f}, {0.95f,0.95f,0.92f}, 0 },
    {  -6.5f,  11.f, 180, {0.15f,0.35f,0.80f}, {0.95f,0.95f,0.92f}, 1 },
    {   6.5f,  11.f, 180, {0.20f,0.65f,0.25f}, {0.95f,0.90f,0.45f}, 2 },
    {  10.5f,  11.f, 180, {0.90f,0.50f,0.10f}, {0.98f,0.93f,0.78f}, 3 },
    { -10.5f, -11.f,   0, {0.55f,0.20f,0.65f}, {0.95f,0.95f,0.92f}, 4 },
    {  -6.5f, -11.f,   0, {0.10f,0.55f,0.60f}, {0.95f,0.95f,0.92f}, 5 },
    {   6.5f, -11.f,   0, {0.80f,0.20f,0.40f}, {0.95f,0.85f,0.85f}, 0 },
    {  10.5f, -11.f,   0, {0.25f,0.45f,0.20f}, {0.90f,0.90f,0.70f}, 1 },
    { -11.f,   6.5f,  90, {0.85f,0.70f,0.10f}, {0.95f,0.95f,0.92f}, 4 },
    { -11.f,  -6.5f,  90, {0.20f,0.30f,0.70f}, {0.90f,0.90f,0.95f}, 3 },
    {  11.f,   6.5f, -90, {0.75f,0.25f,0.15f}, {0.95f,0.95f,0.90f}, 2 },
    {  11.f,  -6.5f, -90, {0.15f,0.50f,0.45f}, {0.95f,0.95f,0.90f}, 5 }
};
static const int NSTALL = sizeof(STALLS) / sizeof(STALLS[0]);

static std::vector<V3> lamps;
static void buildLamps()
{
    lamps.clear();
    float c[4][2] = { { -13.5f, -13.5f }, { 13.5f, -13.5f }, { -13.5f, 13.5f }, { 13.5f, 13.5f } };
    for (int i = 0; i < 4; i++) lamps.push_back(v3(c[i][0], 0.f, c[i][1]));
    float rx[] = { -140, -115, -90, -70, -48, -30, 30, 48, 70, 90, 125, 145 };
    for (int i = 0; i < 12; i++) lamps.push_back(v3(rx[i], 0.f, (i & 1) ? 4.8f : -4.8f));
    float nz[] = { 30, 55, 80, 105, 130 };
    for (int i = 0; i < 5; i++) lamps.push_back(v3((i & 1) ? -4.8f : 4.8f, 0.f, nz[i]));
    float sz[] = { -60, -85, -110, -135 };
    for (int i = 0; i < 4; i++) lamps.push_back(v3((i & 1) ? 4.8f : -4.8f, 0.f, sz[i]));
}

struct Walker
{
    int circle;                      // 0 = line, 1 = circle
    float ax, az, bx, bz;            // line endpoints / (ax,az)=centre for circle
    float rad, speed, phase;
    Col shirt, pants;
};
static std::vector<Walker> walkers;
static void addWalker(int circle, float ax, float az, float bx, float bz, float rad, float speed, float phase, Col shirt, Col pants)
{
    Walker w; w.circle = circle; w.ax = ax; w.az = az; w.bx = bx; w.bz = bz; w.rad = rad;
    w.speed = speed; w.phase = phase; w.shirt = shirt; w.pants = pants; walkers.push_back(w);
}
static void buildWalkers()
{
    walkers.clear();
    Col shirts[6] = { C(0.8f,0.2f,0.2f), C(0.2f,0.4f,0.8f), C(0.9f,0.8f,0.2f), C(0.3f,0.7f,0.3f), C(0.7f,0.4f,0.8f), C(0.9f,0.5f,0.2f) };
    Col pants[3]  = { C(0.25f,0.2f,0.15f), C(0.2f,0.25f,0.4f), C(0.3f,0.3f,0.3f) };
    for (int i = 0; i < 7; i++)
        addWalker(1, 0, 0, 0, 0, 5.2f + 0.45f * i, (i & 1) ? 1.1f : -1.0f, frange(0, 6.28f), shirts[i % 6], pants[i % 3]);
    addWalker(0, -80, 1.8f, -22, 1.8f, 0, 1.4f, 0.1f, shirts[0], pants[0]);
    addWalker(0, 30, -1.8f, 92, -1.8f, 0, 1.3f, 0.6f, shirts[1], pants[1]);
    addWalker(0, 1.8f, 22, 1.8f, 100, 0, 1.2f, 0.3f, shirts[2], pants[2]);
    addWalker(0, -1.8f, -45, -1.8f, -120, 0, 1.3f, 0.8f, shirts[3], pants[0]);
    addWalker(0, -100, 46.5f, -30, 46.5f, 0, 1.2f, 0.5f, shirts[4], pants[1]);
    addWalker(0, 20, 43.5f, 100, 43.5f, 0, 1.4f, 0.2f, shirts[5], pants[2]);
    addWalker(0, 61.8f, 4, 61.8f, 44, 0, 1.2f, 0.9f, shirts[1], pants[0]);
}

// clouds & stars & particles
struct Cloud { float x, y, z, thr; float px[5], py[5], pz[5], ps[5]; };
static std::vector<Cloud> clouds;
static std::vector<V3> stars;
const int NP = 2600;
static float pbx[NP], pby[NP], pbz[NP], pph[NP];

static void buildSky()
{
    rngState = 99u;
    clouds.clear(); stars.clear();
    for (int i = 0; i < 56; i++)
    {
        Cloud c; float ang = frange(0, 2 * PI), r = 150.f + 850.f * sqrtf(frand());
        c.x = cosf(ang) * r; c.z = sinf(ang) * r; c.y = frange(150.f, 290.f); c.thr = frand();
        for (int k = 0; k < 5; k++)
        { c.px[k] = frange(-120, 120); c.py[k] = frange(-12, 12); c.pz[k] = frange(-80, 80); c.ps[k] = frange(90, 190); }
        clouds.push_back(c);
    }
    for (int i = 0; i < 700; i++)
    {
        float a = frange(0, 2 * PI), y = frange(0.04f, 1.f), r = sqrtf(1 - y * y);
        stars.push_back(v3(cosf(a) * r, y, sinf(a) * r));
    }
    for (int i = 0; i < NP; i++) { pbx[i] = frand(); pby[i] = frand(); pbz[i] = frand(); pph[i] = frand(); }
}

//---------------------------------------------------------------------
//  Water ribbons
//---------------------------------------------------------------------
struct Ribbon { std::vector<float> x, z, y, hw, arc; };
static Ribbon rivR, strA, strB;

static void addRibPt(Ribbon& R, float x, float z, float y, float hw)
{
    float a = 0.f;
    if (!R.x.empty()) { float dx = x - R.x.back(), dz = z - R.z.back(); a = R.arc.back() + sqrtf(dx * dx + dz * dz); }
    R.x.push_back(x); R.z.push_back(z); R.y.push_back(y); R.hw.push_back(hw); R.arc.push_back(a);
}
static void buildWater()
{
    for (float x = -230.f; x <= 230.f; x += 4.f)
    {
        float cz = riverZ(x);
        addRibPt(rivR, x, cz, baseHeight(x, cz) - 0.30f, (RIVER_HW + 3.2f) * (1.f - sstep(195.f, 228.f, fabsf(x))));
    }
    for (float z = 200.f; z >= 26.f; z -= 4.f)
    {
        float cx = streamAX(z);
        addRibPt(strA, cx, z, baseHeight(cx, z) - 0.32f, (STREAM_HW + 3.2f) * (1.f - sstep(170.f, 200.f, z)));
    }
    for (float z = 200.f; z >= -33.f; z -= 4.f)
    {
        float cx = streamBX(z);
        addRibPt(strB, cx, z, baseHeight(cx, z) - 0.32f, (STREAM_HW + 3.2f) * (1.f - sstep(170.f, 200.f, z)));
    }
}
static void drawRibbon(const Ribbon& R, float scroll)
{
    int n = (int)R.x.size();
    glMatrixMode(GL_TEXTURE); glLoadIdentity(); glTranslatef(0.f, -scroll, 0.f); glMatrixMode(GL_MODELVIEW);
    glNormal3f(0, 1, 0);
    glBegin(GL_TRIANGLE_STRIP);
    for (int i = 0; i < n; i++)
    {
        int a = i > 0 ? i - 1 : i, b = i < n - 1 ? i + 1 : i;
        float tx = R.x[b] - R.x[a], tz = R.z[b] - R.z[a];
        float l = sqrtf(tx * tx + tz * tz); if (l < 1e-5f) l = 1.f;
        tx /= l; tz /= l;
        float nx = -tz, nz = tx;
        for (int s = 1; s >= -1; s -= 2)
        {
            glTexCoord2f(0.5f + s * R.hw[i] / 10.f, R.arc[i] / 10.f);
            glVertex3f(R.x[i] + nx * R.hw[i] * s, R.y[i], R.z[i] + nz * R.hw[i] * s);
        }
    }
    glEnd();
    glMatrixMode(GL_TEXTURE); glLoadIdentity(); glMatrixMode(GL_MODELVIEW);
}

//---------------------------------------------------------------------
//  Per-frame simulation
//---------------------------------------------------------------------
static void setToast(const char* s) { strncpy(toast, s, 90); toast[90] = 0; toastT = 3.f; }
static void setSeason(int s)
{
    season = s;
    char b[64]; sprintf(b, "Season: %s", SEASON_NAME[s]); setToast(b);
}
static void updateBasis()
{
    float cy = cosf(yaw), sy = sinf(yaw), cp = cosf(pitch), sp = sinf(pitch);
    camF = v3(cp * sy, sp, -cp * cy);
    camR = v3(cy, 0.f, sy);
    camU = v3(-sy * sp, cp, cy * sp);
}
static void updateWeather(float dt)
{
    wTime += dt;
    float p = vnoise(wTime * 0.045f, 3.7f), q = vnoise(wTime * 0.03f, 9.1f);
    effRain  = S.rain * clampf(0.35f + 1.1f * p, 0.f, 1.f);
    effSnow  = S.snowfall * clampf(0.30f + 1.1f * p, 0.f, 1.f);
    effCloud = clampf(S.cloud + (q - 0.5f) * 0.6f, 0.f, 1.f);
    effOver  = clampf(S.overcast * (0.8f + 0.2f * p) + 0.3f * sstep(0.55f, 1.f, effCloud) * (1.f - S.overcast), 0.f, 1.f);
    effWind  = S.wind * (0.6f + 0.8f * vnoise(wTime * 0.2f, 1.3f));
    effSun   = S.sun * (1.f - 0.35f * sstep(0.4f, 0.9f, effCloud));
    flash *= expf(-dt * 6.f);
    if (secondBolt > 0.f) { secondBolt -= dt; if (secondBolt <= 0.f) flash = 0.8f; }
    if (effRain > 0.75f)
    {
        nextBolt -= dt;
        if (nextBolt < 0.f) { flash = 1.f; nextBolt = frange(4.f, 12.f); if (frand() < 0.7f) secondBolt = 0.18f; }
    }
}
static void computeSky()
{
    float a = (tod - 6.f) / 24.f * 2.f * PI;
    float sx = cosf(a), sy = sinf(a), sz = 0.28f, l = sqrtf(sx * sx + sy * sy + sz * sz);
    sunDir = v3(sx / l, sy / l, sz / l);
    float s = sunDir.y; sunH = s;
    Col nightH = C(0.03f, 0.04f, 0.10f), nightZ = C(0.005f, 0.01f, 0.04f);
    Col dayH = C(0.62f, 0.78f, 0.93f),  dayZ = C(0.18f, 0.40f, 0.78f);
    Col duskH = C(0.98f, 0.52f, 0.24f), duskZ = C(0.22f, 0.25f, 0.50f);
    float tDay = sstep(0.05f, 0.40f, s), tNight = sstep(-0.22f, 0.04f, s);
    Col h = mixc(nightH, mixc(duskH, dayH, tDay), tNight);
    Col z = mixc(nightZ, mixc(duskZ, dayZ, tDay), tNight);
    float lh = (h.r + h.g + h.b) / 3.f, lz = (z.r + z.g + z.b) / 3.f;
    float ov = effOver;
    h = mixc(h, mulc(C(lh, lh, lh * 1.03f), 1.f - 0.30f * ov), ov * 0.92f);
    z = mixc(z, mulc(C(lz, lz, lz * 1.03f), 1.f - 0.35f * ov), ov * 0.92f);
    h = mixc(h, C(0.9f, 0.9f, 1.f), flash * 0.7f);
    z = mixc(z, C(0.8f, 0.8f, 0.95f), flash * 0.6f);
    skyH = h; skyZ = z;
    dayAmt = sstep(-0.12f, 0.30f, s);
    nightAmt = 1.f - sstep(-0.25f, 0.05f, s);
    lampOn = 1.f - sstep(0.0f, 0.25f, s);

    float sunI = effSun * sstep(-0.03f, 0.22f, s);
    Col sc = mixc(C(1.0f, 0.62f, 0.35f), C(1.0f, 0.96f, 0.88f), sstep(0.05f, 0.5f, s));
    float moonI = sstep(0.0f, -0.3f, s) * 0.22f * (1.f - 0.5f * effOver);
    Col mc = C(0.45f, 0.55f, 0.9f);
    lightDif[0] = sc.r * sunI + mc.r * moonI; lightDif[1] = sc.g * sunI + mc.g * moonI;
    lightDif[2] = sc.b * sunI + mc.b * moonI; lightDif[3] = 1.f;
    lightDir = (s >= -0.02f) ? sunDir : v3(-sunDir.x, -sunDir.y, -sunDir.z);
    Col amb = mixc(C(0.06f, 0.07f, 0.14f), C(0.34f, 0.36f, 0.42f), dayAmt);
    float k = (1.f + 0.25f * effOver) + 0.f;
    float snowB = 0.06f * S.snow * dayAmt, fl = flash * 0.5f;
    lightAmb[0] = amb.r * k + snowB + fl; lightAmb[1] = amb.g * k + snowB + fl;
    lightAmb[2] = amb.b * k + snowB + fl * 1.1f; lightAmb[3] = 1.f;
}
static float groundClamp(float x, float z) { return terrainH(x, z) + 1.6f; }

static void update(float dt)
{
    simT += dt;
    if (!timePaused) { tod += todRate * dt; if (tod >= 24.f) tod -= 24.f; }
    if (autoSeason)
    {
        autoTimer += dt;
        if (autoTimer > 45.f) { autoTimer = 0.f; setSeason((season + 1) % 3); }
    }
    // season blend (smooth transition)
    float* a = (float*)&S; const float* b = (const float*)&SPRESET[season];
    int nf = (int)(sizeof(Season) / sizeof(float));
    float k = clampf(dt * 1.2f, 0.f, 1.f);
    for (int i = 0; i < nf; i++) a[i] += (b[i] - a[i]) * k;
    updateWeather(dt);
    computeSky();
    waterScroll += dt * 0.28f * S.flow;
    if (toastT > 0.f) toastT -= dt;

    // camera
    float yawSpeed = 1.6f * dt;
    if (keys[200 + 0]) yaw -= yawSpeed;      // arrow left
    if (keys[200 + 2]) yaw += yawSpeed;      // arrow right
    if (keys[200 + 1]) pitch += yawSpeed;    // arrow up
    if (keys[200 + 3]) pitch -= yawSpeed;    // arrow down
    pitch = clampf(pitch, -1.50f, 1.50f);
    updateBasis();
    float fw = 0, rt = 0, up = 0;
    if (keys['w']) fw += 1; if (keys['s']) fw -= 1;
    if (keys['d']) rt += 1; if (keys['a']) rt -= 1;
    if (keys['e'] || keys[' ']) up += 1; if (keys['q']) up -= 1;
    float sp = baseSpeed * (shiftHeld ? 3.f : 1.f) * dt;
    camX += (camF.x * fw + camR.x * rt) * sp;
    camY += (camF.y * fw + 1.f * up) * sp;
    camZ += (camF.z * fw + camR.z * rt) * sp;
    camX = clampf(camX, -385.f, 385.f); camZ = clampf(camZ, -385.f, 385.f);
    camY = clampf(camY, groundClamp(camX, camZ), 700.f);

    // cloud drift
    for (size_t i = 0; i < clouds.size(); i++)
    {
        clouds[i].x += dt * (5.f + 14.f * effWind); clouds[i].z += dt * 2.f;
        if (clouds[i].x > 1100.f) clouds[i].x -= 2200.f;
        if (clouds[i].z > 1100.f) clouds[i].z -= 2200.f;
    }
}

//---------------------------------------------------------------------
//  Drawing: sky
//---------------------------------------------------------------------
static void bbQuad(float cx, float cy, float cz, float sx, float sy)
{
    glTexCoord2f(0, 0); glVertex3f(cx - camR.x * sx - camU.x * sy, cy - camR.y * sx - camU.y * sy, cz - camR.z * sx - camU.z * sy);
    glTexCoord2f(1, 0); glVertex3f(cx + camR.x * sx - camU.x * sy, cy + camR.y * sx - camU.y * sy, cz + camR.z * sx - camU.z * sy);
    glTexCoord2f(1, 1); glVertex3f(cx + camR.x * sx + camU.x * sy, cy + camR.y * sx + camU.y * sy, cz + camR.z * sx + camU.z * sy);
    glTexCoord2f(0, 1); glVertex3f(cx - camR.x * sx + camU.x * sy, cy - camR.y * sx + camU.y * sy, cz - camR.z * sx + camU.z * sy);
}
static Col skyColorAt(float dx, float dy, float dz)
{
    float t = clampf(dy, 0.f, 1.f);
    Col c = mixc(skyH, skyZ, powf(t, 0.55f));
    float g = mx(0.f, dx * sunDir.x + dy * sunDir.y + dz * sunDir.z);
    float amt = powf(g, 8.f) * 0.5f * (1.f - effOver * 0.8f) * sstep(-0.2f, 0.1f, sunH) * (1.f - 0.6f * sstep(0.1f, 0.6f, sunH));
    return addc(c, mulc(C(1.0f, 0.65f, 0.35f), amt));
}
static void discAt(V3 d, float R, Col c, float a)
{
    V3 up = v3(0, 1, 0);
    V3 r = v3(d.y * up.z - d.z * up.y, d.z * up.x - d.x * up.z, d.x * up.y - d.y * up.x);
    float rl = sqrtf(r.x * r.x + r.y * r.y + r.z * r.z); if (rl < 1e-4f) { r = v3(1, 0, 0); rl = 1.f; }
    r.x /= rl; r.y /= rl; r.z /= rl;
    V3 u = v3(r.y * d.z - r.z * d.y, r.z * d.x - r.x * d.z, r.x * d.y - r.y * d.x);
    glColor4f(c.r, c.g, c.b, a);
    glBegin(GL_TRIANGLE_FAN);
    glVertex3f(d.x * 1300.f, d.y * 1300.f, d.z * 1300.f);
    for (int i = 0; i <= 24; i++)
    {
        float an = i * 2.f * PI / 24.f, cs = cosf(an) * R, sn = sinf(an) * R;
        glVertex3f(d.x * 1300.f + r.x * cs + u.x * sn, d.y * 1300.f + r.y * cs + u.y * sn, d.z * 1300.f + r.z * cs + u.z * sn);
    }
    glEnd();
}
static void glowAt(V3 d, float R, Col c, float a)
{
    V3 up = v3(0, 1, 0);
    V3 r = v3(d.y * up.z - d.z * up.y, d.z * up.x - d.x * up.z, d.x * up.y - d.y * up.x);
    float rl = sqrtf(r.x * r.x + r.y * r.y + r.z * r.z); if (rl < 1e-4f) { r = v3(1, 0, 0); rl = 1.f; }
    r.x /= rl; r.y /= rl; r.z /= rl;
    V3 u = v3(r.y * d.z - r.z * d.y, r.z * d.x - r.x * d.z, r.x * d.y - r.y * d.x);
    float cx = d.x * 1290.f, cy = d.y * 1290.f, cz = d.z * 1290.f;
    glColor4f(c.r, c.g, c.b, a);
    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex3f(cx - r.x * R - u.x * R, cy - r.y * R - u.y * R, cz - r.z * R - u.z * R);
    glTexCoord2f(1, 0); glVertex3f(cx + r.x * R - u.x * R, cy + r.y * R - u.y * R, cz + r.z * R - u.z * R);
    glTexCoord2f(1, 1); glVertex3f(cx + r.x * R + u.x * R, cy + r.y * R + u.y * R, cz + r.z * R + u.z * R);
    glTexCoord2f(0, 1); glVertex3f(cx - r.x * R + u.x * R, cy - r.y * R + u.y * R, cz - r.z * R + u.z * R);
    glEnd();
}
static void drawSky()
{
    glDisable(GL_LIGHTING); glDisable(GL_FOG); glDisable(GL_DEPTH_TEST); glDisable(GL_TEXTURE_2D);
    glPushMatrix();
    glTranslatef(camX, camY, camZ);
    // dome
    const int RINGS = 14, SEG = 32; const float R = 1500.f;
    for (int r = 0; r < RINGS; r++)
    {
        float l0 = -0.12f + (PI / 2 + 0.12f) * r / RINGS, l1 = -0.12f + (PI / 2 + 0.12f) * (r + 1) / RINGS;
        glBegin(GL_QUAD_STRIP);
        for (int s = 0; s <= SEG; s++)
        {
            float an = s * 2.f * PI / SEG, ca = cosf(an), sa = sinf(an);
            float ls[2] = { l0, l1 };
            for (int k = 0; k < 2; k++)
            {
                float cl = cosf(ls[k]), sl = sinf(ls[k]);
                float dx = ca * cl, dy = sl, dz = sa * cl;
                Col c = skyColorAt(dx, dy, dz);
                glColor3f(c.r, c.g, c.b);
                glVertex3f(dx * R, dy * R, dz * R);
            }
        }
        glEnd();
    }
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    // stars
    float sa = nightAmt * (1.f - effOver) * (1.f - 0.5f * flash);
    if (sa > 0.02f)
    {
        glPointSize(1.7f);
        glBegin(GL_POINTS);
        for (size_t i = 0; i < stars.size(); i++)
        {
            float tw = 0.65f + 0.35f * sinf((float)simT * 2.5f + i * 1.7f);
            glColor4f(1.f, 1.f, 0.95f, sa * tw);
            glVertex3f(stars[i].x * 1400.f, stars[i].y * 1400.f, stars[i].z * 1400.f);
        }
        glEnd();
    }
    // sun & moon
    if (sunH > -0.2f)
    {
        glEnable(GL_TEXTURE_2D); glBindTexture(GL_TEXTURE_2D, tex[T_GLOW]);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        Col wc = mixc(C(1.f, 0.55f, 0.25f), C(1.f, 0.95f, 0.8f), sstep(0.0f, 0.5f, sunH));
        glowAt(sunDir, 420.f, wc, 0.65f * (1.f - 0.85f * effOver));
        glDisable(GL_TEXTURE_2D); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        discAt(sunDir, 38.f, mixc(C(1.f, 0.7f, 0.4f), C(1.f, 0.98f, 0.9f), sstep(0.0f, 0.5f, sunH)), 1.f - 0.9f * effOver);
    }
    V3 md = v3(-sunDir.x, -sunDir.y, -sunDir.z);
    if (md.y > -0.2f)
    {
        glEnable(GL_TEXTURE_2D); glBindTexture(GL_TEXTURE_2D, tex[T_GLOW]);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        glowAt(md, 260.f, C(0.5f, 0.6f, 0.9f), 0.45f * (1.f - effOver));
        glDisable(GL_TEXTURE_2D); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        discAt(md, 28.f, C(0.92f, 0.94f, 1.f), 1.f - 0.92f * effOver);
    }
    // clouds
    glEnable(GL_TEXTURE_2D); glBindTexture(GL_TEXTURE_2D, tex[T_CLOUD]);
    float br = 0.16f + 0.84f * dayAmt;
    Col cc = mixc(C(1.f, 1.f, 1.f), C(0.42f, 0.43f, 0.47f), effOver);
    cc = mixc(cc, C(1.f, 0.75f, 0.55f), (1.f - sstep(0.05f, 0.4f, sunH)) * dayAmt * 0.5f * (1.f - effOver));
    glBegin(GL_QUADS);
    for (size_t i = 0; i < clouds.size(); i++)
    {
        const Cloud& c = clouds[i];
        float al = sstep(c.thr, c.thr + 0.2f, effCloud) * (0.55f + 0.4f * effOver);
        if (al < 0.01f) continue;
        glColor4f(cc.r * br + 0.02f, cc.g * br + 0.02f, cc.b * br + 0.05f, al);
        for (int k = 0; k < 5; k++)
            bbQuad(c.x + c.px[k] - camX, c.y + c.py[k] - camY, c.z + c.pz[k] - camZ, c.ps[k], c.ps[k] * 0.55f);
    }
    glEnd();
    glPopMatrix();
    glDisable(GL_BLEND); glDisable(GL_TEXTURE_2D); glEnable(GL_DEPTH_TEST);
}

//---------------------------------------------------------------------
//  Drawing: terrain, roads, bridges
//---------------------------------------------------------------------
static void drawTerrain()
{
    updateTerrainColors();
    glEnable(GL_LIGHTING); useTex(T_NOISE);
    glEnableClientState(GL_VERTEX_ARRAY); glEnableClientState(GL_NORMAL_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);  glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glVertexPointer(3, GL_FLOAT, 0, &tpos[0]);
    glNormalPointer(GL_FLOAT, 0, &tnor[0]);
    glColorPointer(3, GL_FLOAT, 0, &tcol[0]);
    glTexCoordPointer(2, GL_FLOAT, 0, &ttex[0]);
    glDrawElements(GL_TRIANGLES, (GLsizei)tidx.size(), GL_UNSIGNED_INT, &tidx[0]);
    glDisableClientState(GL_VERTEX_ARRAY); glDisableClientState(GL_NORMAL_ARRAY);
    glDisableClientState(GL_COLOR_ARRAY);  glDisableClientState(GL_TEXTURE_COORD_ARRAY);
}
static void roadQuad(float x0, float z0, float x1, float z1, float y, float tile)
{
    glNormal3f(0, 1, 0);
    glBegin(GL_QUADS);
    glTexCoord2f(x0 / tile, z1 / tile); glVertex3f(x0, y, z1);
    glTexCoord2f(x1 / tile, z1 / tile); glVertex3f(x1, y, z1);
    glTexCoord2f(x1 / tile, z0 / tile); glVertex3f(x1, y, z0);
    glTexCoord2f(x0 / tile, z0 / tile); glVertex3f(x0, y, z0);
    glEnd();
}
static Col cobbleTint()
{
    Col t = C(1.f, 1.f, 1.f);
    t = mixc(t, C(0.60f, 0.63f, 0.70f), S.wet * 0.8f);
    t = mixc(t, C(0.93f, 0.95f, 1.0f), S.snow * 0.62f);
    return t;
}
static void drawRoads()
{
    glEnable(GL_LIGHTING);
    glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(-1.f, -1.f);
    // dirt border
    useTex(T_NOISE);
    Col dirt = mixc(C(0.36f, 0.30f, 0.22f), C(0.9f, 0.92f, 0.96f), S.snow * 0.8f);
    setCol(mulc(dirt, 1.f - 0.25f * S.wet));
    for (size_t i = 0; i < roads.size(); i++)
    {
        const RoadSeg& r = roads[i]; float e = r.w * 0.5f + 0.9f;
        roadQuad(mn(r.x0, r.x1) - (r.x0 == r.x1 ? e : 0.f), mn(r.z0, r.z1) - (r.z0 == r.z1 ? e : 0.f),
                 mx(r.x0, r.x1) + (r.x0 == r.x1 ? e : 0.f), mx(r.z0, r.z1) + (r.z0 == r.z1 ? e : 0.f), 0.04f, 6.f);
    }
    // plaza border
    roadQuad(-16.f, -16.f, 16.f, 16.f, 0.04f, 6.f);
    // cobblestones
    useTex(T_COBBLE);
    setCol(cobbleTint());
    for (size_t i = 0; i < roads.size(); i++)
    {
        const RoadSeg& r = roads[i]; float e = r.w * 0.5f;
        roadQuad(mn(r.x0, r.x1) - (r.x0 == r.x1 ? e : 0.f), mn(r.z0, r.z1) - (r.z0 == r.z1 ? e : 0.f),
                 mx(r.x0, r.x1) + (r.x0 == r.x1 ? e : 0.f), mx(r.z0, r.z1) + (r.z0 == r.z1 ? e : 0.f), 0.07f, 4.f);
    }
    roadQuad(-15.f, -15.f, 15.f, 15.f, 0.07f, 3.f);   // market plaza
    glDisable(GL_POLYGON_OFFSET_FILL);
}
static void drawBridge(const Bridge& B)
{
    glPushMatrix();
    glTranslatef(B.cx, 0.f, B.cz);
    if (B.axis == 0) glRotatef(90.f, 0, 1, 0);
    float W = B.width * 0.5f, L = B.len * 0.5f;
    useTex(T_COBBLE);
    Col st = mixc(C(0.62f, 0.60f, 0.58f), C(0.93f, 0.95f, 1.f), S.snow * 0.6f);
    setCol(mulc(st, 1.f - 0.2f * S.wet));
    texBox(-W, -0.35f, -L, W, 0.10f, L, 3.f, true);                    // deck
    texBox(-W, 0.10f, -L, -W + 0.5f, 1.0f, L, 3.f);                    // parapets
    texBox(W - 0.5f, 0.10f, -L, W, 1.0f, L, 3.f);
    setCol(mulc(st, 0.8f));
    texBox(-W - 0.1f, 1.0f, -L - 0.1f, -W + 0.6f, 1.15f, L + 0.1f, 3.f);
    texBox(W - 0.6f, 1.0f, -L - 0.1f, W + 0.1f, 1.15f, L + 0.1f, 3.f);
    for (int s = -1; s <= 1; s += 2)
        for (int e = -1; e <= 1; e += 2)
            texBox(s * W - 0.35f, 0.10f, e * L - 0.35f, s * W + 0.35f, 1.5f, e * L + 0.35f, 3.f);
    glPopMatrix();
}

//---------------------------------------------------------------------
//  Drawing: houses
//---------------------------------------------------------------------
static void drawWindow(float x, float y, float z, float yawDeg, const House& H, bool shutters)
{
    glPushMatrix();
    glTranslatef(x, y, z); glRotatef(yawDeg, 0, 1, 0);
    useTex(-1);
    glColor3f(0.93f, 0.90f, 0.82f);
    quadN(v3(-0.55f, -0.7f, 0.f), v3(0.55f, -0.7f, 0.f), v3(0.55f, 0.7f, 0.f), v3(-0.55f, 0.7f, 0.f), 1, 1);
    if (shutters)
    {
        setCol(H.door);
        quadN(v3(-0.95f, -0.7f, 0.01f), v3(-0.57f, -0.7f, 0.01f), v3(-0.57f, 0.7f, 0.01f), v3(-0.95f, 0.7f, 0.01f), 1, 1);
        quadN(v3(0.57f, -0.7f, 0.01f), v3(0.95f, -0.7f, 0.01f), v3(0.95f, 0.7f, 0.01f), v3(0.57f, 0.7f, 0.01f), 1, 1);
    }
    bool lit = lampOn > H.litAt;
    Col g = lit ? C(1.0f, 0.82f, 0.45f) : mulc(C(0.30f, 0.42f, 0.52f), 0.15f + 0.85f * dayAmt);
    glDisable(GL_LIGHTING);
    setCol(g);
    glBegin(GL_QUADS);
    glVertex3f(-0.44f, -0.6f, 0.02f); glVertex3f(0.44f, -0.6f, 0.02f);
    glVertex3f(0.44f, 0.6f, 0.02f);   glVertex3f(-0.44f, 0.6f, 0.02f);
    glEnd();
    glColor3f(0.25f, 0.18f, 0.10f);
    glBegin(GL_QUADS);
    glVertex3f(-0.44f, -0.03f, 0.03f); glVertex3f(0.44f, -0.03f, 0.03f);
    glVertex3f(0.44f, 0.03f, 0.03f);   glVertex3f(-0.44f, 0.03f, 0.03f);
    glVertex3f(-0.03f, -0.6f, 0.03f);  glVertex3f(0.03f, -0.6f, 0.03f);
    glVertex3f(0.03f, 0.6f, 0.03f);    glVertex3f(-0.03f, 0.6f, 0.03f);
    glEnd();
    glEnable(GL_LIGHTING);
    glPopMatrix();
}

static void wallTex(const House& H)
{
    static const int ids[4] = { T_NOISE, T_TILES, T_PLANKS, T_COBBLE };
    useTex(ids[H.wtex]);
}
static float wallScale(const House& H)
{
    static const float sc[4] = { 4.f, 2.f, 2.5f, 4.f };
    return sc[H.wtex];
}

static void drawRoof(const House& H, float h, float hw, float hd, Col rc)
{
    float ov = 0.45f, ex = hw + ov, ez = hd + ov, rh = H.rh;
    float L = sqrtf(ez * ez + rh * rh);
    float tu = 2.f * ex / 2.5f, tv = L / 2.5f;
    Col wc = mulc(H.wall, 1.f - 0.18f * S.wet);
    float sc = wallScale(H);
    useTex(T_TILES); setCol(rc);
    switch (H.roofT)
    {
    case 0: // gable
        quadN(v3(-ex, h, ez), v3(ex, h, ez), v3(ex, h + rh, 0), v3(-ex, h + rh, 0), tu, tv);
        quadN(v3(ex, h, -ez), v3(-ex, h, -ez), v3(-ex, h + rh, 0), v3(ex, h + rh, 0), tu, tv);
        {
            float yb = h + rh * (1.f - hd / ez);
            wallTex(H); setCol(wc);
            quadN(v3(-hw, yb, hd), v3(-hw, yb, -hd), v3(-hw, h + rh, 0), v3(-hw, h + rh, 0), hd * 2 / sc, rh / sc);
            quadN(v3(hw, yb, -hd), v3(hw, yb, hd), v3(hw, h + rh, 0), v3(hw, h + rh, 0), hd * 2 / sc, rh / sc);
        }
        break;
    case 1: // hip
        {
            float rl = mx(0.4f, hw - hd * 0.9f);
            quadN(v3(-ex, h, ez), v3(ex, h, ez), v3(rl, h + rh, 0), v3(-rl, h + rh, 0), tu, tv);
            quadN(v3(ex, h, -ez), v3(-ex, h, -ez), v3(-rl, h + rh, 0), v3(rl, h + rh, 0), tu, tv);
            quadN(v3(ex, h, ez), v3(ex, h, -ez), v3(rl, h + rh, 0), v3(rl, h + rh, 0), tu, tv);
            quadN(v3(-ex, h, -ez), v3(-ex, h, ez), v3(-rl, h + rh, 0), v3(-rl, h + rh, 0), tu, tv);
        }
        break;
    case 2: // pyramid
        quadN(v3(-ex, h, ez), v3(ex, h, ez), v3(0, h + rh, 0), v3(0, h + rh, 0), tu, tv);
        quadN(v3(ex, h, -ez), v3(-ex, h, -ez), v3(0, h + rh, 0), v3(0, h + rh, 0), tu, tv);
        quadN(v3(ex, h, ez), v3(ex, h, -ez), v3(0, h + rh, 0), v3(0, h + rh, 0), tu, tv);
        quadN(v3(-ex, h, -ez), v3(-ex, h, ez), v3(0, h + rh, 0), v3(0, h + rh, 0), tu, tv);
        break;
    case 3: // shed (mono-pitch)
        {
            quadN(v3(-ex, h, ez), v3(ex, h, ez), v3(ex, h + rh, -ez), v3(-ex, h + rh, -ez), tu, tv);
            float yb2 = h + rh * (ez + hd) / (2.f * ez);
            wallTex(H); setCol(wc);
            quadN(v3(-hw, h, -hd), v3(hw, h, -hd), v3(hw, yb2, -hd), v3(-hw, yb2, -hd), 2.f * hw / sc, (yb2 - h) / sc);
            quadN(v3(-hw, h, hd), v3(-hw, h, -hd), v3(-hw, yb2, -hd), v3(-hw, yb2, -hd), hd * 2 / sc, (yb2 - h) / sc);
            quadN(v3(hw, h, -hd), v3(hw, h, hd), v3(hw, yb2, -hd), v3(hw, yb2, -hd), hd * 2 / sc, (yb2 - h) / sc);
        }
        break;
    default: // gambrel (barn style)
        {
            float z1 = ez * 0.55f, y1 = h + rh * 0.62f, y2 = h + rh;
            quadN(v3(-ex, h, ez), v3(ex, h, ez), v3(ex, y1, z1), v3(-ex, y1, z1), tu, tv * 0.6f);
            quadN(v3(-ex, y1, z1), v3(ex, y1, z1), v3(ex, y2, 0), v3(-ex, y2, 0), tu, tv * 0.5f);
            quadN(v3(ex, h, -ez), v3(-ex, h, -ez), v3(-ex, y1, -z1), v3(ex, y1, -z1), tu, tv * 0.6f);
            quadN(v3(ex, y1, -z1), v3(-ex, y1, -z1), v3(-ex, y2, 0), v3(ex, y2, 0), tu, tv * 0.5f);
            wallTex(H); setCol(wc);
            for (int sg = -1; sg <= 1; sg += 2)
            {
                float x = sg * hw;
                glNormal3f((float)sg, 0.f, 0.f);
                glBegin(GL_POLYGON);
                glTexCoord2f(hd / sc, 0.f);        glVertex3f(x, h, hd);
                glTexCoord2f(-hd / sc, 0.f);       glVertex3f(x, h, -hd);
                glTexCoord2f(-z1 / sc, (y1 - h) / sc); glVertex3f(x, y1, -z1);
                glTexCoord2f(0.f, (y2 - h) / sc);  glVertex3f(x, y2, 0);
                glTexCoord2f(z1 / sc, (y1 - h) / sc);  glVertex3f(x, y1, z1);
                glEnd();
            }
        }
        break;
    }
}

static void drawHouse(const House& H)
{
    glPushMatrix();
    glTranslatef(H.x, 0.f, H.z); glRotatef(H.rot, 0, 1, 0);
    float w = H.w, d = H.d, h = H.h, hw = w * 0.5f, hd = d * 0.5f;
    float wetK = 1.f - 0.18f * S.wet;
    Col wc = mulc(H.wall, wetK);
    Col rc = mixc(mulc(H.roof, wetK), C(0.95f, 0.96f, 1.0f), S.snow * 0.92f);

    // foundation + walls
    useTex(T_COBBLE); setCol(mixc(C(0.55f, 0.55f, 0.55f), C(0.95f, 0.96f, 1.f), S.snow * 0.4f));
    texBox(-hw - 0.15f, -0.4f, -hd - 0.15f, hw + 0.15f, 0.5f, hd + 0.15f, 3.f);
    wallTex(H); setCol(wc);
    texBox(-hw, 0.5f, -hd, hw, h + 0.15f, hd, wallScale(H));
    if (H.floors == 2)
    {
        useTex(T_PLANKS); glColor3f(0.30f, 0.20f, 0.12f);
        texBox(-hw - 0.06f, h * 0.5f - 0.12f, -hd - 0.06f, hw + 0.06f, h * 0.5f + 0.12f, hd + 0.06f, 2.f);
    }

    // door + step
    float doorX = (w > 8.5f) ? -w * 0.18f : 0.f;
    useTex(-1); setCol(H.door);
    quadN(v3(doorX - 0.55f, 0.5f, hd + 0.03f), v3(doorX + 0.55f, 0.5f, hd + 0.03f),
          v3(doorX + 0.55f, 2.6f, hd + 0.03f), v3(doorX - 0.55f, 2.6f, hd + 0.03f), 1, 1);
    glColor3f(0.25f, 0.18f, 0.10f);
    quadN(v3(doorX - 0.62f, 2.6f, hd + 0.025f), v3(doorX + 0.62f, 2.6f, hd + 0.025f),
          v3(doorX + 0.62f, 2.72f, hd + 0.025f), v3(doorX - 0.62f, 2.72f, hd + 0.025f), 1, 1);
    glColor3f(0.9f, 0.8f, 0.3f);
    quadN(v3(doorX + 0.35f, 1.5f, hd + 0.04f), v3(doorX + 0.45f, 1.5f, hd + 0.04f),
          v3(doorX + 0.45f, 1.6f, hd + 0.04f), v3(doorX + 0.35f, 1.6f, hd + 0.04f), 1, 1);
    useTex(T_COBBLE); glColor3f(0.6f, 0.6f, 0.6f);
    texBox(doorX - 0.9f, 0.f, hd, doorX + 0.9f, 0.5f, hd + 0.8f, 2.f);

    // windows
    int nslot = (int)(w / 2.8f); if (nslot < 2) nslot = 2;
    float towerEdge = (H.annex == 2) ? (-hw + 2.3f) : -1e9f;
    for (int i = 0; i < nslot; i++)
    {
        float sx = -hw + (i + 0.5f) * w / nslot;
        if (sx < towerEdge) continue;
        if (fabsf(sx - doorX) >= 1.25f) drawWindow(sx, 2.0f, hd + 0.02f, 0.f, H, H.shut != 0);
        if (H.floors == 2) drawWindow(sx, h - 1.7f, hd + 0.02f, 0.f, H, H.shut != 0);
    }
    drawWindow(-w * 0.25f, 2.0f, -hd - 0.02f, 180.f, H, false);
    drawWindow(w * 0.25f, 2.0f, -hd - 0.02f, 180.f, H, false);
    if (H.annex != 1) drawWindow(hw + 0.02f, 2.0f, 0.f, 90.f, H, false);
    if (H.annex != 2) drawWindow(-hw - 0.02f, 2.0f, 0.f, -90.f, H, false);
    if (H.floors == 2)
    {
        if (H.annex != 1) drawWindow(hw + 0.02f, h - 1.7f, 0.f, 90.f, H, false);
        if (H.annex != 2) drawWindow(-hw - 0.02f, h - 1.7f, 0.f, -90.f, H, false);
    }

    drawRoof(H, h, hw, hd, rc);

    // chimney
    if (H.chimney)
    {
        float cx = w * 0.28f, cz = -d * 0.18f, top = H.h + H.rh + 1.1f;
        useTex(T_TILES); glColor3f(0.55f, 0.32f, 0.26f);
        texBox(cx - 0.4f, h - 0.4f, cz - 0.4f, cx + 0.4f, top, cz + 0.4f, 1.5f);
        glColor3f(0.25f, 0.22f, 0.22f);
        texBox(cx - 0.5f, top - 0.12f, cz - 0.5f, cx + 0.5f, top + 0.08f, cz + 0.5f, 1.5f);
    }

    // porch
    if (H.porch)
    {
        float pw = mn(w * 0.5f, 4.2f), px0 = doorX - pw * 0.5f, px1 = doorX + pw * 0.5f;
        useTex(T_COBBLE); glColor3f(0.6f, 0.6f, 0.6f);
        texBox(px0, 0.f, hd, px1, 0.3f, hd + 2.4f, 2.f);
        useTex(T_PLANKS); glColor3f(0.5f, 0.35f, 0.2f);
        texBox(px0, 0.3f, hd + 2.2f, px0 + 0.18f, 2.7f, hd + 2.38f, 1.f);
        texBox(px1 - 0.18f, 0.3f, hd + 2.2f, px1, 2.7f, hd + 2.38f, 1.f);
        float yb = mx(h - 0.25f, 2.9f), yf = 2.65f;
        useTex(T_TILES); setCol(rc);
        quadN(v3(px0 - 0.2f, yf, hd + 2.6f), v3(px1 + 0.2f, yf, hd + 2.6f), v3(px1 + 0.2f, yb, hd), v3(px0 - 0.2f, yb, hd), pw / 2.f, 1.5f);
    }

    // side wing
    if (H.annex == 1)
    {
        float ad = hd * 0.75f, ah = mx(2.8f, h * 0.72f);
        wallTex(H); setCol(wc);
        texBox(hw, 0.5f, -ad, hw + 3.2f, ah, ad, wallScale(H));
        useTex(T_TILES); setCol(rc);
        quadN(v3(hw - 0.1f, ah + 0.9f, ad + 0.3f), v3(hw - 0.1f, ah + 0.9f, -ad - 0.3f),
              v3(hw + 3.5f, ah, -ad - 0.3f), v3(hw + 3.5f, ah, ad + 0.3f), 2.f, 2.f);
        wallTex(H); setCol(wc);
        quadN(v3(hw, ah, ad), v3(hw + 3.2f, ah, ad), v3(hw, ah + 0.9f, ad), v3(hw, ah + 0.9f, ad), 1.f, 0.5f);
        quadN(v3(hw + 3.2f, ah, -ad), v3(hw, ah, -ad), v3(hw, ah + 0.9f, -ad), v3(hw, ah + 0.9f, -ad), 1.f, 0.5f);
        drawWindow(hw + 1.6f, 2.0f, ad + 0.02f, 0.f, H, false);
    }
    // corner tower
    if (H.annex == 2)
    {
        float tx0 = -hw - 1.2f, tx1 = -hw + 1.8f, tz0 = hd - 2.6f, tz1 = hd + 0.4f, th = h + 3.2f;
        float cx = (tx0 + tx1) * 0.5f, cz = (tz0 + tz1) * 0.5f, e = 1.9f, ap = th + 2.8f;
        wallTex(H); setCol(wc);
        texBox(tx0, 0.5f, tz0, tx1, th, tz1, wallScale(H));
        useTex(T_TILES); setCol(rc);
        quadN(v3(cx - e, th, cz + e), v3(cx + e, th, cz + e), v3(cx, ap, cz), v3(cx, ap, cz), 2.f, 2.f);
        quadN(v3(cx + e, th, cz - e), v3(cx - e, th, cz - e), v3(cx, ap, cz), v3(cx, ap, cz), 2.f, 2.f);
        quadN(v3(cx + e, th, cz + e), v3(cx + e, th, cz - e), v3(cx, ap, cz), v3(cx, ap, cz), 2.f, 2.f);
        quadN(v3(cx - e, th, cz - e), v3(cx - e, th, cz + e), v3(cx, ap, cz), v3(cx, ap, cz), 2.f, 2.f);
        drawWindow(cx, 2.0f, tz1 + 0.02f, 0.f, H, false);
        drawWindow(cx, th - 1.4f, tz1 + 0.02f, 0.f, H, false);
        drawWindow(tx0 - 0.02f, th - 1.4f, cz, -90.f, H, false);
    }
    glPopMatrix();
}

//---------------------------------------------------------------------
//  Drawing: trees
//---------------------------------------------------------------------
static void sph(float x, float y, float z, float r, int sl)
{
    glPushMatrix(); glTranslatef(x, y, z); glutSolidSphere(r, sl, sl - 2); glPopMatrix();
}
static void cube(float x, float y, float z, float sx, float sy, float sz)
{
    glPushMatrix(); glTranslatef(x, y, z); glScalef(sx, sy, sz); glutSolidCube(1.0); glPopMatrix();
}
static void drawTree(const Tree& t)
{
    float dx = t.x - camX, dz = t.z - camZ, d2 = dx * dx + dz * dz;
    if (d2 > 330.f * 330.f) return;
    int sl = d2 > 150.f * 150.f ? 6 : 8;
    glPushMatrix();
    glTranslatef(t.x, t.y, t.z); glScalef(t.s, t.s, t.s);
    glRotatef(sinf((float)simT * 1.7f + t.ph * 6.28f) * effWind * 2.5f, 0, 0, 1);
    if (t.type == 0)
    {   // deciduous
        glColor3f(0.35f, 0.24f, 0.14f);
        cube(0, 1.2f, 0, 0.45f, 2.4f, 0.45f);
        float lf = S.leaf;
        if (lf > 0.04f)
        {
            setCol(mulc(C(S.lr, S.lg, S.lb), 0.85f + 0.3f * t.ph));
            sph(0, 3.5f, 0, 2.3f * lf, sl); sph(1.4f, 2.9f, 0.5f, 1.6f * lf, sl); sph(-1.2f, 3.0f, -0.8f, 1.7f * lf, sl);
        }
        if (lf < 0.6f)
        {
            glDisable(GL_LIGHTING);
            glColor3f(0.30f, 0.22f, 0.15f); glLineWidth(2.f);
            glBegin(GL_LINES);
            float e[6][3] = { {1.2f,3.6f,0.4f}, {-1.0f,3.8f,-0.6f}, {0.3f,4.5f,0.2f}, {-0.6f,3.3f,0.9f}, {0.9f,3.2f,-0.9f}, {0.f,3.0f,-1.2f} };
            for (int i = 0; i < 6; i++) { glVertex3f(0, 2.2f, 0); glVertex3f(e[i][0], e[i][1], e[i][2]); }
            glEnd();
            glEnable(GL_LIGHTING);
        }
    }
    else
    {   // pine
        glColor3f(0.30f, 0.20f, 0.12f);
        cube(0, 0.7f, 0, 0.4f, 1.4f, 0.4f);
        Col pc = mixc(mulc(C(0.07f, 0.28f, 0.12f), 0.8f + 0.4f * t.ph), C(0.92f, 0.95f, 1.f), S.snow * 0.7f);
        setCol(mulc(pc, 1.f - 0.15f * S.wet));
        for (int k = 0; k < 3; k++)
        {
            glPushMatrix(); glTranslatef(0, 1.1f + k * 1.4f, 0); glRotatef(-90.f, 1, 0, 0);
            glutSolidCone(2.1f - k * 0.5f, 2.8f - k * 0.3f, sl, 1);
            glPopMatrix();
        }
    }
    glPopMatrix();
}

//---------------------------------------------------------------------
//  Drawing: market (stalls + fountain), lamps, villagers
//---------------------------------------------------------------------
static GLUquadric* quad = 0;

static void drawGoods(int g)
{
    useTex(-1);
    float y = 0.95f, z = 0.8f;
    switch (g)
    {
    case 0: // apples
        for (int i = 0; i < 10; i++)
        {
            float x = -1.2f + 0.27f * i;
            glColor3f((i % 3 == 0) ? 0.9f : 0.8f, (i % 3 == 1) ? 0.7f : 0.15f, 0.1f);
            sph(x, y + 0.14f, z + ((i & 1) ? 0.08f : -0.08f), 0.14f, 8);
        }
        break;
    case 1: // vegetable crates
        for (int i = 0; i < 3; i++)
        {
            float x = -0.95f + 0.95f * i;
            glColor3f(0.45f, 0.32f, 0.18f); cube(x, y + 0.12f, z, 0.75f, 0.24f, 0.5f);
            glColor3f(i == 0 ? 0.2f : (i == 1 ? 0.9f : 0.8f), i == 0 ? 0.6f : (i == 1 ? 0.5f : 0.15f), 0.15f);
            for (int k = 0; k < 4; k++) sph(x - 0.25f + k * 0.17f, y + 0.3f, z + ((k & 1) ? 0.07f : -0.07f), 0.11f, 8);
        }
        break;
    case 2: // cloth rolls
        {
            float cr[5][3] = { {0.8f,0.2f,0.2f}, {0.2f,0.4f,0.8f}, {0.9f,0.8f,0.2f}, {0.3f,0.7f,0.4f}, {0.7f,0.3f,0.7f} };
            for (int i = 0; i < 5; i++) { glColor3f(cr[i][0], cr[i][1], cr[i][2]); cube(-1.1f + 0.55f * i, y + 0.15f, z, 0.45f, 0.3f, 0.45f); }
        }
        break;
    case 3: // pottery
        for (int i = 0; i < 6; i++)
        {
            glColor3f(0.7f, 0.4f, 0.25f);
            glPushMatrix(); glTranslatef(-1.2f + 0.48f * i, y + 0.18f, z); glScalef(1.f, 1.3f, 1.f);
            glutSolidSphere(0.18, 8, 6); glPopMatrix();
        }
        break;
    case 4: // bread
        for (int i = 0; i < 8; i++)
        {
            glColor3f(0.8f, 0.6f, 0.3f);
            glPushMatrix(); glTranslatef(-1.2f + 0.34f * i, y + 0.1f, z + ((i & 1) ? 0.1f : -0.1f)); glScalef(1.7f, 0.8f, 0.9f);
            glutSolidSphere(0.12, 8, 6); glPopMatrix();
        }
        break;
    default: // fish
        glColor3f(0.4f, 0.4f, 0.45f); cube(0, y + 0.1f, z, 2.4f, 0.2f, 0.6f);
        for (int i = 0; i < 6; i++)
        {
            glColor3f(0.6f, 0.7f, 0.8f);
            glPushMatrix(); glTranslatef(-1.0f + 0.4f * i, y + 0.25f, z); glScalef(2.0f, 0.6f, 0.8f);
            glutSolidSphere(0.1, 8, 6); glPopMatrix();
        }
        break;
    }
}
static void drawStall(const Stall& s)
{
    glPushMatrix();
    glTranslatef(s.x, 0.07f, s.z); glRotatef(s.rot, 0, 1, 0);
    Col wood = mulc(C(0.6f, 0.42f, 0.26f), 1.f - 0.2f * S.wet);
    useTex(T_PLANKS); setCol(wood);
    float px[2] = { -1.6f, 1.6f };
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
        {
            float zz = (j == 0) ? -1.0f : 1.2f, hgt = (j == 0) ? 2.95f : 2.45f;
            texBox(px[i] - 0.07f, 0.f, zz - 0.07f, px[i] + 0.07f, hgt, zz + 0.07f, 1.f);
        }
    texBox(-1.5f, 0.f, 0.5f, 1.5f, 0.95f, 1.0f, 1.5f);
    setCol(mulc(wood, 0.8f)); texBox(-1.6f, 0.95f, 0.45f, 1.6f, 1.02f, 1.1f, 1.5f);
    setCol(wood);             texBox(-1.5f, 0.f, -1.0f, 1.5f, 1.2f, -0.8f, 1.5f);
    // striped awning
    useTex(-1);
    for (int k = 0; k < 6; k++)
    {
        float x0 = -1.9f + k * (3.8f / 6.f), x1 = x0 + 3.8f / 6.f;
        Col c = mixc((k & 1) ? s.b : s.a, C(0.95f, 0.96f, 1.f), S.snow * 0.35f);
        setCol(c);
        quadN(v3(x0, 2.45f, 1.4f), v3(x1, 2.45f, 1.4f), v3(x1, 2.95f, -1.1f), v3(x0, 2.95f, -1.1f), 1, 1);
        setCol((k & 1) ? s.a : s.b);
        quadN(v3(x0, 2.45f, 1.4f), v3(x1, 2.45f, 1.4f), v3(x1, 2.1f, 1.4f), v3(x0, 2.1f, 1.4f), 1, 1);
    }
    drawGoods(s.goods);
    useTex(T_PLANKS); setCol(wood);
    texBox(1.9f, 0.f, 0.3f, 2.5f, 0.6f, 0.9f, 1.f);
    glColor3f(0.4f, 0.28f, 0.16f); useTex(-1);
    glPushMatrix(); glTranslatef(-2.2f, 0.35f, 0.5f); glScalef(0.5f, 0.7f, 0.5f); glutSolidSphere(1.0, 10, 8); glPopMatrix();
    glPopMatrix();
}
static void drawFountain()
{
    bool frozen = S.snow > 0.6f;
    useTex(-1);
    glPushMatrix();
    glTranslatef(0.f, 0.07f, 0.f); glRotatef(-90.f, 1, 0, 0);
    Col st = mixc(C(0.62f, 0.60f, 0.58f), C(0.93f, 0.95f, 1.f), S.snow * 0.5f);
    setCol(mulc(st, 1.f - 0.2f * S.wet));
    gluCylinder(quad, 2.9, 2.9, 0.9, 28, 1);
    glPushMatrix(); glTranslatef(0, 0, 0.9f); gluDisk(quad, 2.3, 2.9, 28, 1); glPopMatrix();
    gluCylinder(quad, 2.3, 2.3, 0.9, 28, 1);
    glPushMatrix(); glTranslatef(0, 0, 0.62f);
    if (frozen) glColor3f(0.80f, 0.90f, 0.96f); else glColor3f(0.18f, 0.42f, 0.68f);
    gluDisk(quad, 0, 2.3, 28, 1);
    glPopMatrix();
    setCol(mulc(st, 0.9f));
    glPushMatrix(); glTranslatef(0, 0, 0.6f); gluCylinder(quad, 0.4, 0.3, 1.7, 14, 1); glPopMatrix();
    glPushMatrix(); glTranslatef(0, 0, 2.2f); gluCylinder(quad, 0.3, 0.9, 0.35, 16, 1);
    glTranslatef(0, 0, 0.35f);
    if (frozen) glColor3f(0.80f, 0.90f, 0.96f); else glColor3f(0.18f, 0.42f, 0.68f);
    gluDisk(quad, 0, 0.9, 16, 1);
    glPopMatrix();
    glPopMatrix();
    if (!frozen)
    {   // water spray
        glDisable(GL_LIGHTING); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glPointSize(3.f); glEnable(GL_POINT_SMOOTH);
        glBegin(GL_POINTS);
        for (int k = 0; k < 60; k++)
        {
            float u = wrapf((float)simT * 0.8f + k * 0.1137f, 1.f);
            float ang = k * 2.399963f, r = 2.0f * u, y = 2.65f + 6.f * u - 8.f * u * u;
            glColor4f(0.8f, 0.9f, 1.f, 0.85f * (1.f - 0.3f * u));
            glVertex3f(cosf(ang) * r, y, sinf(ang) * r);
        }
        glEnd();
        glDisable(GL_POINT_SMOOTH); glDisable(GL_BLEND); glEnable(GL_LIGHTING);
    }
}
static void drawLamp(const V3& p)
{
    glPushMatrix();
    glTranslatef(p.x, 0.07f, p.z);
    useTex(-1); glColor3f(0.15f, 0.15f, 0.17f);
    texBox(-0.09f, 0.f, -0.09f, 0.09f, 4.0f, 0.09f, 1.f);
    texBox(-0.3f, 3.95f, -0.3f, 0.3f, 4.1f, 0.3f, 1.f);
    texBox(-0.35f, 4.72f, -0.35f, 0.35f, 4.82f, 0.35f, 1.f);
    glDisable(GL_LIGHTING);
    Col bc = (lampOn > 0.05f) ? C(1.0f, 0.85f, 0.5f) : mulc(C(0.8f, 0.8f, 0.7f), 0.4f + 0.6f * dayAmt);
    setCol(bc);
    glPushMatrix(); glTranslatef(0, 4.4f, 0); glutSolidSphere(0.3, 10, 8); glPopMatrix();
    glEnable(GL_LIGHTING);
    glPopMatrix();
}
static void drawWalker(const Walker& w)
{
    float t = (float)simT, x, z, hd;
    if (w.circle)
    {
        float ang = w.phase + t * w.speed / w.rad, sg = (w.speed > 0.f) ? 1.f : -1.f;
        x = w.ax + cosf(ang) * w.rad; z = w.az + sinf(ang) * w.rad;
        hd = atan2f(-sinf(ang) * sg, cosf(ang) * sg) * 180.f / PI;
    }
    else
    {
        float dx = w.bx - w.ax, dz = w.bz - w.az, len = sqrtf(dx * dx + dz * dz);
        float u = wrapf(w.phase + t * w.speed / len, 2.f);
        float s = (u < 1.f) ? u : 2.f - u, dir = (u < 1.f) ? 1.f : -1.f;
        x = w.ax + dx * s; z = w.az + dz * s;
        hd = atan2f(dx * dir, dz * dir) * 180.f / PI;
    }
    float sw = sinf(t * 5.f + w.phase * 10.f) * 28.f;
    glPushMatrix();
    glTranslatef(x, 0.07f, z); glRotatef(hd, 0, 1, 0);
    setCol(w.pants);
    for (int s = -1; s <= 1; s += 2)
    {
        glPushMatrix(); glTranslatef(s * 0.13f, 0.82f, 0.f); glRotatef(s * sw, 1, 0, 0);
        glTranslatef(0, -0.4f, 0); glScalef(0.17f, 0.8f, 0.2f); glutSolidCube(1.0); glPopMatrix();
    }
    setCol(w.shirt); cube(0, 1.15f, 0, 0.46f, 0.65f, 0.26f);
    for (int s = -1; s <= 1; s += 2)
    {
        glPushMatrix(); glTranslatef(s * 0.3f, 1.43f, 0.f); glRotatef(-s * sw, 1, 0, 0);
        glTranslatef(0, -0.28f, 0); glScalef(0.1f, 0.56f, 0.12f); glutSolidCube(1.0); glPopMatrix();
    }
    glColor3f(0.9f, 0.72f, 0.58f); sph(0, 1.62f, 0, 0.16f, 8);
    glColor3f(0.35f, 0.22f, 0.12f);
    glPushMatrix(); glTranslatef(0, 1.72f, 0); glRotatef(-90.f, 1, 0, 0); glutSolidCone(0.17, 0.2, 8, 1); glPopMatrix();
    glPopMatrix();
}

//---------------------------------------------------------------------
//  Drawing: water, effects (smoke, glows, rain, snow)
//---------------------------------------------------------------------
static void drawWater()
{
    glEnable(GL_LIGHTING); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    useTex(T_WATER);
    GLfloat spec[4] = { 0.9f, 0.9f, 0.9f, 1.f }, zero[4] = { 0.f, 0.f, 0.f, 1.f };
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, spec); glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 70.f);
    glColor4f(S.wr, S.wg, S.wb, S.wa);
    drawRibbon(rivR, waterScroll);
    drawRibbon(strA, waterScroll * 1.5f);
    drawRibbon(strB, waterScroll * 1.5f);
    // pond
    glMatrixMode(GL_TEXTURE); glLoadIdentity(); glTranslatef(waterScroll * 0.15f, waterScroll * 0.10f, 0.f); glMatrixMode(GL_MODELVIEW);
    glNormal3f(0, 1, 0);
    glBegin(GL_TRIANGLE_FAN);
    glTexCoord2f(POND_X / 10.f, POND_Z / 10.f); glVertex3f(POND_X, -0.30f, POND_Z);
    for (int i = 0; i <= 32; i++)
    {
        float a = i * 2.f * PI / 32.f, px = POND_X + cosf(a) * (POND_R + 3.2f), pz = POND_Z + sinf(a) * (POND_R + 3.2f);
        glTexCoord2f(px / 10.f, pz / 10.f); glVertex3f(px, -0.30f, pz);
    }
    glEnd();
    glMatrixMode(GL_TEXTURE); glLoadIdentity(); glMatrixMode(GL_MODELVIEW);
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, zero);
    glDepthMask(GL_TRUE); glDisable(GL_BLEND);
}
static void drawEffects()
{
    glDisable(GL_LIGHTING); glDisable(GL_FOG); glEnable(GL_BLEND); glDepthMask(GL_FALSE);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    // chimney smoke
    useTex(T_CLOUD);
    float sb = 0.30f + 0.55f * dayAmt;
    glBegin(GL_QUADS);
    for (int i = 0; i < NHOUSE; i++)
    {
        const House& H = HOUSES[i];
        if (!H.chimney) continue;
        for (int k = 0; k < 7; k++)
        {
            float ph = wrapf((float)simT * 0.30f + k / 7.f + i * 0.13f, 1.f);
            float x = H.chx + ph * (2.f + 5.f * effWind) + sinf(ph * 7.f + k) * 0.4f;
            float y = H.chy + ph * 7.f, z = H.chz + ph * 1.2f, sz = 0.5f + ph * 2.0f;
            float al = (1.f - ph) * 0.35f * (0.55f + 0.45f * clampf(S.snow + effOver, 0.f, 1.f));
            glColor4f(sb * 0.75f, sb * 0.75f, sb * 0.8f, al);
            bbQuad(x, y, z, sz, sz);
        }
    }
    glEnd();
    // lamp glows
    if (lampOn > 0.02f)
    {
        useTex(T_GLOW); glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        glColor4f(1.f, 0.8f, 0.4f, 0.85f * lampOn);
        glBegin(GL_QUADS);
        for (size_t i = 0; i < lamps.size(); i++) bbQuad(lamps[i].x, 4.4f, lamps[i].z, 3.0f, 3.0f);
        glEnd();
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    }
    useTex(-1);
    // rain
    const float SX = 80.f, SY = 50.f, SZ = 80.f;
    double t = simT;
    if (effRain > 0.03f)
    {
        glLineWidth(1.2f);
        glColor4f(0.75f, 0.82f, 0.92f, 0.5f);
        float vx = effWind * 8.f, vz = effWind * 2.5f;
        int n = (int)(NP * effRain);
        glBegin(GL_LINES);
        for (int i = 0; i < n; i++)
        {
            float fall = 24.f + pph[i] * 10.f;
            float qx = pbx[i] * SX + (float)fmod(vx * t, (double)SX);
            float qy = pby[i] * SY - (float)fmod(fall * t, (double)SY);
            float qz = pbz[i] * SZ + (float)fmod(vz * t, (double)SZ);
            float px = camX + wrapf(qx - camX, SX) - SX * 0.5f;
            float py = camY + wrapf(qy - camY, SY) - SY * 0.5f;
            float pz = camZ + wrapf(qz - camZ, SZ) - SZ * 0.5f;
            glVertex3f(px, py, pz); glVertex3f(px - vx * 0.05f, py + fall * 0.05f, pz - vz * 0.05f);
        }
        glEnd();
    }
    if (effSnow > 0.03f)
    {
        glEnable(GL_POINT_SMOOTH); glPointSize(3.5f);
        glColor4f(1.f, 1.f, 1.f, 0.9f);
        int n = (int)(NP * effSnow);
        float vx = effWind * 2.f;
        glBegin(GL_POINTS);
        for (int i = 0; i < n; i++)
        {
            float fall = 2.0f + pph[i] * 1.6f;
            float qx = pbx[i] * SX + (float)fmod(vx * t, (double)SX) + sinf((float)t * 0.8f + pph[i] * 20.f) * 1.3f;
            float qy = pby[i] * SY - (float)fmod(fall * t, (double)SY);
            float qz = pbz[i] * SZ + cosf((float)t * 0.6f + pph[i] * 15.f) * 1.3f;
            glVertex3f(camX + wrapf(qx - camX, SX) - SX * 0.5f, camY + wrapf(qy - camY, SY) - SY * 0.5f,
                       camZ + wrapf(qz - camZ, SZ) - SZ * 0.5f);
        }
        glEnd();
        glDisable(GL_POINT_SMOOTH);
    }
    glDepthMask(GL_TRUE); glDisable(GL_BLEND);
}

//---------------------------------------------------------------------
//  HUD (buttons + text)
//---------------------------------------------------------------------
struct Button { int x, y, w, h; const char* label; int id; };
static Button BTN[] =
{
    { 12,  12, 100, 30, "1  Summer", 1 }, { 118, 12, 100, 30, "2  Rainy", 2 }, { 224, 12, 100, 30, "3  Winter", 3 },
    { 330, 12,  96, 30, "Auto (C)", 9 },
    { 12,  48,  70, 26, "Dawn", 5 },  { 88, 48, 70, 26, "Noon", 6 }, { 164, 48, 70, 26, "Dusk", 7 }, { 240, 48, 70, 26, "Night", 8 },
    { 316, 48, 110, 26, "Pause time (T)", 4 }
};
static const int NBTN = sizeof(BTN) / sizeof(BTN[0]);

static void doAction(int id)
{
    switch (id)
    {
    case 1: setSeason(0); break;
    case 2: setSeason(1); break;
    case 3: setSeason(2); break;
    case 4: timePaused = !timePaused; setToast(timePaused ? "Time paused" : "Time running"); break;
    case 5: tod = 6.0f; break;
    case 6: tod = 12.0f; break;
    case 7: tod = 18.2f; break;
    case 8: tod = 23.5f; break;
    case 9: autoSeason = !autoSeason; autoTimer = 0.f; setToast(autoSeason ? "Auto season cycle ON" : "Auto season cycle OFF"); break;
    }
}
static int buttonAt(int x, int y)
{
    for (int i = 0; i < NBTN; i++)
        if (x >= BTN[i].x && x <= BTN[i].x + BTN[i].w && y >= BTN[i].y && y <= BTN[i].y + BTN[i].h) return i;
    return -1;
}
static float textW(const char* s, void* font) { int w = 0; for (; *s; s++) w += glutBitmapWidth(font, *s); return (float)w; }
static void text(float x, float y, const char* s, void* font, float r, float g, float b)
{
    glColor3f(0.f, 0.f, 0.f);
    glRasterPos2f(x + 1.f, y + 1.f); for (const char* p = s; *p; p++) glutBitmapCharacter(font, *p);
    glColor3f(r, g, b);
    glRasterPos2f(x, y); for (const char* p = s; *p; p++) glutBitmapCharacter(font, *p);
}
static const char* weatherName()
{
    if (effRain > 0.8f) return "Heavy rain & thunder";
    if (effRain > 0.05f) return "Rain";
    if (effSnow > 0.7f) return "Snowfall";
    if (effSnow > 0.05f) return "Light snow";
    if (effOver > 0.35f || effCloud > 0.7f) return "Overcast";
    if (effCloud > 0.4f) return "Partly cloudy";
    return "Clear sky";
}
static void drawHUD()
{
    glDisable(GL_DEPTH_TEST); glDisable(GL_LIGHTING); glDisable(GL_FOG); glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); gluOrtho2D(0, winW, winH, 0);
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity();

    int hover = buttonAt(mouseX, mouseY);
    for (int i = 0; i < NBTN; i++)
    {
        const Button& b = BTN[i];
        bool active = (b.id >= 1 && b.id <= 3 && season == b.id - 1) || (b.id == 4 && timePaused) || (b.id == 9 && autoSeason);
        float a = active ? 0.85f : 0.55f;
        if (i == hover) a = 0.9f;
        if (active) glColor4f(0.15f, 0.45f, 0.75f, a); else glColor4f(0.08f, 0.10f, 0.14f, a);
        glBegin(GL_QUADS);
        glVertex2f((float)b.x, (float)b.y); glVertex2f((float)(b.x + b.w), (float)b.y);
        glVertex2f((float)(b.x + b.w), (float)(b.y + b.h)); glVertex2f((float)b.x, (float)(b.y + b.h));
        glEnd();
        glColor4f(1.f, 1.f, 1.f, i == hover ? 0.9f : 0.35f);
        glBegin(GL_LINE_LOOP);
        glVertex2f((float)b.x, (float)b.y); glVertex2f((float)(b.x + b.w), (float)b.y);
        glVertex2f((float)(b.x + b.w), (float)(b.y + b.h)); glVertex2f((float)b.x, (float)(b.y + b.h));
        glEnd();
        void* f = GLUT_BITMAP_HELVETICA_12;
        text(b.x + (b.w - textW(b.label, f)) * 0.5f, (float)(b.y + b.h * 0.5f + 5), b.label, f, 1.f, 1.f, 1.f);
    }

    // title + info panel (top right)
    char line[160];
    void* big = GLUT_BITMAP_HELVETICA_18; void* sm = GLUT_BITMAP_HELVETICA_12;
    const char* title = "INTERACTIVE VILLAGE SIMULATOR";
    text(winW - textW(title, big) - 16.f, 26.f, title, big, 1.f, 0.95f, 0.75f);
    int hh = (int)tod, mm = (int)((tod - hh) * 60.f);
    sprintf(line, "Time %02d:%02d   |   %s   |   %s", hh, mm, SEASON_NAME[season], weatherName());
    text(winW - textW(line, sm) - 16.f, 48.f, line, sm, 1.f, 1.f, 1.f);
    sprintf(line, "FPS %.0f   |   Fly speed %.0f   |   Pos %.0f, %.0f, %.0f", fpsSmooth, baseSpeed, camX, camY, camZ);
    text(winW - textW(line, sm) - 16.f, 66.f, line, sm, 0.85f, 0.9f, 1.f);

    if (toastT > 0.f)
    {
        float a = clampf(toastT, 0.f, 1.f);
        glColor4f(0.f, 0.f, 0.f, 0.5f * a);
        float tw = textW(toast, big) + 30.f, x0 = (winW - tw) * 0.5f;
        glBegin(GL_QUADS);
        glVertex2f(x0, 92.f); glVertex2f(x0 + tw, 92.f); glVertex2f(x0 + tw, 126.f); glVertex2f(x0, 126.f);
        glEnd();
        text(x0 + 15.f, 116.f, toast, big, 1.f, 1.f, 1.f);
    }
    if (showHelp)
    {
        const char* L[] = {
            "CONTROLS",
            "W A S D  move     Q / E (or Space)  down / up     Shift  fast",
            "Hold left or right mouse + drag  look around     Arrow keys  look     Mouse wheel  fly speed",
            "1 / 2 / 3  Summer / Rainy / Winter     C  auto-cycle seasons",
            "T  pause time     [ ]  slower / faster time     N  next time of day",
            "R  reset camera     F  fullscreen     H  hide help     Esc  quit"
        };
        int n = sizeof(L) / sizeof(L[0]);
        float ph = 14.f + n * 17.f;
        glColor4f(0.f, 0.f, 0.f, 0.45f);
        glBegin(GL_QUADS);
        glVertex2f(10.f, winH - ph - 10.f); glVertex2f(640.f, winH - ph - 10.f);
        glVertex2f(640.f, winH - 10.f);     glVertex2f(10.f, winH - 10.f);
        glEnd();
        for (int i = 0; i < n; i++)
            text(20.f, winH - ph + 8.f + i * 17.f, L[i], sm, i == 0 ? 1.f : 0.92f, i == 0 ? 0.9f : 0.95f, i == 0 ? 0.5f : 1.f);
    }
    glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW);
    glDisable(GL_BLEND); glEnable(GL_DEPTH_TEST);
}

//---------------------------------------------------------------------
//  Main display
//---------------------------------------------------------------------
static void display()
{
    glClearColor(skyH.r, skyH.g, skyH.b, 1.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    gluLookAt(camX, camY, camZ, camX + camF.x, camY + camF.y, camZ + camF.z, 0, 1, 0);

    drawSky();

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LIGHTING); glEnable(GL_LIGHT0);
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, lightAmb);
    GLfloat pos[4] = { lightDir.x, lightDir.y, lightDir.z, 0.f };
    GLfloat dif[4] = { lightDif[0], lightDif[1], lightDif[2], 1.f };
    GLfloat spc[4] = { lightDif[0] * 0.9f, lightDif[1] * 0.9f, lightDif[2] * 0.9f, 1.f };
    GLfloat zero[4] = { 0.f, 0.f, 0.f, 1.f };
    glLightfv(GL_LIGHT0, GL_POSITION, pos);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, dif);
    glLightfv(GL_LIGHT0, GL_SPECULAR, spc);
    glLightfv(GL_LIGHT0, GL_AMBIENT, zero);
    glEnable(GL_FOG);
    GLfloat fc[4] = { skyH.r, skyH.g, skyH.b, 1.f };
    glFogi(GL_FOG_MODE, GL_EXP2); glFogfv(GL_FOG_COLOR, fc); glFogf(GL_FOG_DENSITY, S.fogD);

    drawTerrain();
    drawRoads();
    useTex(-1);
    for (size_t i = 0; i < bridges.size(); i++) drawBridge(bridges[i]);
    for (int i = 0; i < NHOUSE; i++) drawHouse(HOUSES[i]);
    for (int i = 0; i < NSTALL; i++) drawStall(STALLS[i]);
    drawFountain();
    useTex(-1);
    for (size_t i = 0; i < lamps.size(); i++) drawLamp(lamps[i]);
    if (lampOn < 0.85f) for (size_t i = 0; i < walkers.size(); i++) drawWalker(walkers[i]);
    useTex(-1);
    for (size_t i = 0; i < trees.size(); i++) drawTree(trees[i]);
    drawWater();
    drawEffects();
    drawHUD();
    glutSwapBuffers();
}

//---------------------------------------------------------------------
//  Input & window callbacks
//---------------------------------------------------------------------
static void resetCamera()
{
    camX = -60.f; camY = 32.f; camZ = 120.f; yaw = 0.46f; pitch = -0.22f;
}
static void reshape(int w, int h)
{
    if (h < 1) h = 1;
    winW = w; winH = h;
    glViewport(0, 0, w, h);
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    gluPerspective(60.0, (double)w / h, 0.4, 3500.0);
    glMatrixMode(GL_MODELVIEW);
}
static void keyDown(unsigned char k, int, int)
{
    shiftHeld = (glutGetModifiers() & GLUT_ACTIVE_SHIFT) != 0;
    if (k == 27) exit(0);
    unsigned char lk = (unsigned char)tolower(k);
    keys[lk] = true;
    switch (lk)
    {
    case '1': doAction(1); break;
    case '2': doAction(2); break;
    case '3': doAction(3); break;
    case 't': doAction(4); break;
    case 'c': doAction(9); break;
    case 'n':
        {
            float presets[4] = { 6.0f, 12.0f, 18.2f, 23.5f };
            int nxt = 0;
            for (int i = 0; i < 4; i++) if (presets[i] > tod + 0.05f) { nxt = i; break; }
            tod = presets[nxt];
        }
        break;
    case '[': todRate = mx(0.02f, todRate / 1.5f); break;
    case ']': todRate = mn(4.0f, todRate * 1.5f); break;
    case 'r': resetCamera(); break;
    case 'h': showHelp = !showHelp; break;
    case 'f':
        fullscreen = !fullscreen;
        if (fullscreen) glutFullScreen(); else { glutReshapeWindow(1280, 720); glutPositionWindow(60, 40); }
        break;
    }
}
static void keyUp(unsigned char k, int, int)
{
    shiftHeld = (glutGetModifiers() & GLUT_ACTIVE_SHIFT) != 0;
    keys[(unsigned char)tolower(k)] = false;
}
static void specialDown(int k, int, int)
{
    shiftHeld = (glutGetModifiers() & GLUT_ACTIVE_SHIFT) != 0;
    if (k >= GLUT_KEY_LEFT && k <= GLUT_KEY_DOWN) keys[200 + k - GLUT_KEY_LEFT] = true;
}
static void specialUp(int k, int, int)
{
    if (k >= GLUT_KEY_LEFT && k <= GLUT_KEY_DOWN) keys[200 + k - GLUT_KEY_LEFT] = false;
}
static void mouseBtn(int b, int st, int x, int y)
{
    mouseX = x; mouseY = y;
    if (b == GLUT_LEFT_BUTTON && st == GLUT_DOWN)
    {
        int i = buttonAt(x, y);
        if (i >= 0) { doAction(BTN[i].id); return; }
    }
    if (b == GLUT_LEFT_BUTTON || b == GLUT_RIGHT_BUTTON)
    {
        dragLook = (st == GLUT_DOWN);
        lastMX = x; lastMY = y;
    }
    if (st == GLUT_DOWN && (b == 3 || b == 4))
        baseSpeed = clampf(baseSpeed * (b == 3 ? 1.15f : 1.f / 1.15f), 5.f, 250.f);
}
static void mouseMove(int x, int y)
{
    mouseX = x; mouseY = y;
    if (dragLook)
    {
        yaw += (x - lastMX) * 0.0035f;
        pitch = clampf(pitch - (y - lastMY) * 0.0035f, -1.50f, 1.50f);
        lastMX = x; lastMY = y;
    }
}
static void idle()
{
    int now = glutGet(GLUT_ELAPSED_TIME);
    float dt = (now - lastMs) * 0.001f; lastMs = now;
    if (dt > 0.1f) dt = 0.1f;
    if (dt <= 0.f) dt = 0.001f;
    fpsSmooth = fpsSmooth * 0.95f + (1.f / dt) * 0.05f;
    update(dt);
    glutPostRedisplay();
}

//---------------------------------------------------------------------
static void initGL()
{
    glEnable(GL_DEPTH_TEST); glShadeModel(GL_SMOOTH);
    glEnable(GL_NORMALIZE);
    glEnable(GL_COLOR_MATERIAL); glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    glHint(GL_FOG_HINT, GL_NICEST);
    quad = gluNewQuadric(); gluQuadricNormals(quad, GLU_SMOOTH); gluQuadricTexture(quad, GL_FALSE);
    memset(keys, 0, sizeof(keys));
}

int main(int argc, char** argv)
{
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(winW, winH);
    glutInitWindowPosition(60, 40);
    glutCreateWindow("Interactive Village Simulator");

    printf("Building world, please wait...\n");
    initGL();
    makeTextures();
    buildRoads();
    prepareHouses();
    buildTerrain();
    buildTrees();
    buildLamps();
    buildWalkers();
    buildSky();
    buildWater();
    updateBasis();
    updateWeather(0.f);
    computeSky();
    printf("Done. Controls are shown on screen (press H to hide).\n");

    glutDisplayFunc(display);
    glutReshapeFunc(reshape);
    glutKeyboardFunc(keyDown);
    glutKeyboardUpFunc(keyUp);
    glutSpecialFunc(specialDown);
    glutSpecialUpFunc(specialUp);
    glutMouseFunc(mouseBtn);
    glutMotionFunc(mouseMove);
    glutPassiveMotionFunc(mouseMove);
    glutIdleFunc(idle);
    glutIgnoreKeyRepeat(1);
    lastMs = glutGet(GLUT_ELAPSED_TIME);
#ifdef VILLAGE_TEST
    for (int i = 0; i < 400; i++)
    {
        if (i == 100) season = 1; if (i == 200) season = 2; if (i == 300) { season = 0; tod = 23.f; }
        update(0.05f); display();
    }
#endif
    glutMainLoop();
    return 0;
}
