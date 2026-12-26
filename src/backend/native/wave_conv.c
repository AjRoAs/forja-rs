// RDNA 3: all the channels of a pixel are contiguous. A lane takes 16 of
// them from each of four windows, and 16 weights of each of two filters.
INLINE idx pixel(idx w, Params p) {
    w = LEAST(w, p.v[1] - 1);
    idx line = w / p.v[19];
    return line / p.v[18] * p.v[20] + line % p.v[18] * p.v[21] + w % p.v[19] * p.v[22];
}
INLINE fragment channels(const ushort* a) {
    union { uint4 v[2]; fragment f; } u;
    u.v[0] = *(const uint4*)a;
    u.v[1] = *(const uint4*)(a + 8);
    return u.f;
}
KERNEL BOUNDS CONV(idx* o, const ushort* a, const ushort* b, Params p) {
    const int BM = 64, BN = 256;
    TILE_OF(GROUP_ID)
    idx t = LOCAL_ID, row = i0 + t / 128 * 32, col = j0 + t / 32 % 4 * 64;
    sums8 totals[2][4] = {};
    idx window[4];
    UNROLL for (int j = 0; j < 4; j++) window[j] = b0 + pixel(col + j * 16 + t % 16, p);
    for (idx k = 0; k < last; k += 16) {
        idx tap = k / STORED;
        idx offset = tap / (K1 * K2) * p.v[23] + tap / K2 % K1 * p.v[24] + tap % K2 * p.v[25] + k % STORED;
        fragment x[2], y[4];
        UNROLL for (int i = 0; i < 2; i++) x[i] = channels(a + a0 + LEAST(row + i * 16 + t % 16, m - 1) * p.v[9] + k);
        UNROLL for (int j = 0; j < 4; j++) y[j] = channels(b + window[j] + offset);
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 4; j++) totals[i][j] = MMA(x[i], y[j], totals[i][j]);
    }
    UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 4; j++) UNROLL for (int e = 0; e < 8; e++)
        PUT(row + i * 16 + 2 * e + t / 16 % 2, col + j * 16 + t % 16, totals[i][j][e]);
}
