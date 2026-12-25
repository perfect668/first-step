// Orthographic triangle z-buffer for recorded meshes. No simulation or interpolation in time.
#include <algorithm>
#include <cmath>

extern "C" void draw(int w, int h, int count, unsigned char *rgb, const float *verts,
                     const int *faces, const float *colors) {
    auto *depth = new float[w*h];
    std::fill_n(depth, w*h, -1.e10f);
    for (int i = 0; i < count; ++i) {
        const auto *a = verts + 3*faces[3*i];
        const auto *b = verts + 3*faces[3*i+1];
        const auto *c = verts + 3*faces[3*i+2];
        float bx = b[0]-a[0], by = b[1]-a[1], cx = c[0]-a[0], cy = c[1]-a[1];
        float det = bx*cy-by*cx;
        if (std::abs(det) < 1.e-8f) continue;
        int left = std::max(0, int(std::floor(std::min({a[0], b[0], c[0]}))));
        int top = std::max(0, int(std::floor(std::min({a[1], b[1], c[1]}))));
        int right = std::min(w-1, int(std::ceil(std::max({a[0], b[0], c[0]}))));
        int bottom = std::min(h-1, int(std::ceil(std::max({a[1], b[1], c[1]}))));
        for (int y = top; y <= bottom; ++y) for (int x = left; x <= right; ++x) {
            float u = ((x-a[0])*cy-(y-a[1])*cx)/det;
            float v = ((y-a[1])*bx-(x-a[0])*by)/det;
            if (u < -1.e-6f || v < -1.e-6f || u+v > 1.000001f) continue;
            float z = a[2] + u*(b[2]-a[2]) + v*(c[2]-a[2]);
            int p = y*w+x;
            if (z <= depth[p]) continue;
            depth[p] = z;
            for (int j = 0; j < 3; ++j) rgb[3*p+j] = (unsigned char)colors[3*i+j];
        }
    }
    delete[] depth;
}
