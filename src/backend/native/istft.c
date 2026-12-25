// The overlap-add of an inverse STFT (src/tensor/overlap.rs): a is the frames, b the window.
// Parameters: frames per signal, samples per frame, step, samples kept, first sample kept.
KERNEL istft_overlap(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    ITEM;
    idx count = PARAM(0), frame = PARAM(1), step = PARAM(2), used = PARAM(3);
    idx s = i % used + PARAM(4), row = i / used;
    idx first = s >= frame ? (s - frame) / step + 1 : 0;
    idx last = s / step < count - 1 ? s / step : count - 1;
    float num = 0.0f, den = 0.0f;
    for (idx f = first; f <= last; f++) {
        idx j = s - f * step;
        float w = b[j];
        num += a[(row * count + f) * frame + j] * w;
        den += w * w;
    }
    o[i] = num / den;
}
