#ifndef SEATBOX_WL_CAPTURE_H
#define SEATBOX_WL_CAPTURE_H

/* ---------- Cursor compositing (high-contrast cyan/white crosshair + ring) ---------- */
static void composite_cursor(uint8_t *buf, uint32_t w, uint32_t h, int cx, int cy, bool is_bgrx) {
    if (cx < 0 || cy < 0 || (uint32_t)cx >= w || (uint32_t)cy >= h) return;
    int r_outer = 10, r_inner = 7;
    for (int dy = -r_outer; dy <= r_outer; dy++) {
        int py = cy + dy;
        if (py < 0 || (uint32_t)py >= h) continue;
        for (int dx = -r_outer; dx <= r_outer; dx++) {
            int px = cx + dx;
            if (px < 0 || (uint32_t)px >= w) continue;
            int d2 = dx * dx + dy * dy;
            bool on_ring = (d2 <= r_outer * r_outer && d2 >= r_inner * r_inner);
            bool on_cross = ((abs(dx) <= 1 && abs(dy) <= 5) || (abs(dy) <= 1 && abs(dx) <= 5));
            if (!on_ring && !on_cross) continue;
            uint8_t *p = buf + ((size_t)py * w + (size_t)px) * 4;
            uint8_t R = on_cross ? 255 : 0;
            uint8_t G = 255;
            uint8_t B = on_cross ? 64 : 255;
            if (is_bgrx) { p[0] = B; p[1] = G; p[2] = R; p[3] = 255; }
            else         { p[0] = R; p[1] = G; p[2] = B; p[3] = 255; }
        }
    }
}

/* ---------- Full-frame 64-bit FNV-1a hash ---------- */
static uint64_t fast_frame_hash(const uint8_t *buf, size_t nbytes) {
    uint64_t h = 14695981039346656037ULL;
    size_t i = 0;
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t v;
        memcpy(&v, buf + i, 8);
        h ^= v;
        h *= 1099511628211ULL;
    }
    if (i < nbytes) {
        uint64_t tail = 0;
        memcpy(&tail, buf + i, nbytes - i);
        h ^= tail;
        h *= 1099511628211ULL;
    }
    return h;
}

/* Escape arbitrary bytes into a JSON string body (without surrounding quotes).
 * Always NUL-terminates dst when dst_cap > 0. */
static void json_escape_str(const char *src, char *dst, size_t dst_cap) {
    if (dst_cap == 0) return;
    size_t o = 0;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    for (const unsigned char *p = (const unsigned char *)src; *p != '\0'; p++) {
        unsigned char c = *p;
        const char *esc = NULL;
        char ubuf[7];
        switch (c) {
            case '"':  esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\b': esc = "\\b";  break;
            case '\f': esc = "\\f";  break;
            case '\n': esc = "\\n";  break;
            case '\r': esc = "\\r";  break;
            case '\t': esc = "\\t";  break;
            default:
                if (c < 0x20) {
                    snprintf(ubuf, sizeof(ubuf), "\\u%04x", (unsigned int)c);
                    esc = ubuf;
                }
                break;
        }
        if (esc) {
            size_t elen = strlen(esc);
            if (o + elen >= dst_cap) break;
            memcpy(dst + o, esc, elen);
            o += elen;
        } else {
            if (o + 1 >= dst_cap) break;
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
}

static void reply_error(const char *msg) {
    char esc[256];
    json_escape_str(msg, esc, sizeof(esc));
    printf("{\"ok\":false,\"error\":\"%s\"}\n", esc);
    fflush(stdout);
}

static bool ensure_work_buf(AppState *st, size_t need) {
    if (need <= st->work_buf_cap) return true;
    uint8_t *nb = (uint8_t *)realloc(st->work_buf, need);
    if (!nb) return false;
    st->work_buf = nb;
    st->work_buf_cap = need;
    return true;
}

static bool ensure_rot_buf(AppState *st, size_t need) {
    if (need <= st->rot_buf_cap) return true;
    uint8_t *nb = (uint8_t *)realloc(st->rot_buf, need);
    if (!nb) return false;
    st->rot_buf = nb;
    st->rot_buf_cap = need;
    return true;
}

static bool ensure_prev_diff_buf(AppState *st, size_t need) {
    if (need <= st->prev_diff_cap) return true;
    uint8_t *nb = (uint8_t *)realloc(st->prev_diff_pixels, need);
    if (!nb) return false;
    st->prev_diff_pixels = nb;
    st->prev_diff_cap = need;
    return true;
}

/* Convert raw wl_output buffer into upright visual orientation for transforms 1..7.
 * Zero-copy fast path for WL_OUTPUT_TRANSFORM_NORMAL (0). */
static bool prepare_upright_frame(AppState *st, const uint8_t **src_out,
                                  uint32_t *w_out, uint32_t *h_out,
                                  uint32_t *stride_out, bool *y_inv_out) {
    uint32_t bw = st->buf_w;
    uint32_t bh = st->buf_h;
    uint32_t bstride = st->buf_stride;
    bool raw_y_inv = (st->cap_flags & ZWLR_SCREENCOPY_FRAME_V1_FLAGS_Y_INVERT) != 0;
    int32_t tr = st->out_transform;

    if (tr == WL_OUTPUT_TRANSFORM_NORMAL) {
        *src_out = (const uint8_t *)st->shm_data;
        *w_out = bw;
        *h_out = bh;
        *stride_out = bstride;
        *y_inv_out = raw_y_inv;
        return true;
    }
    if (tr < 0 || tr > WL_OUTPUT_TRANSFORM_FLIPPED_270) {
        reply_error("unsupported_transform");
        return false;
    }

    uint32_t uw = transform_swaps_axes(tr) ? bh : bw;
    uint32_t uh = transform_swaps_axes(tr) ? bw : bh;
    if ((size_t)uh > SIZE_MAX / ((size_t)uw * 4)) {
        reply_error("oom");
        return false;
    }
    size_t rneed = (size_t)uw * (size_t)uh * 4;
    if (!ensure_rot_buf(st, rneed)) {
        reply_error("oom");
        return false;
    }

    const uint8_t *raw = (const uint8_t *)st->shm_data;
    uint32_t *dst = (uint32_t *)st->rot_buf;
    for (uint32_t uy = 0; uy < uh; uy++) {
        uint32_t *drow = dst + (size_t)uy * uw;
        for (uint32_t ux = 0; ux < uw; ux++) {
            uint32_t bx = 0, by = 0;
            switch (tr) {
                case WL_OUTPUT_TRANSFORM_90:
                    bx = uy;
                    by = bh - 1 - ux;
                    break;
                case WL_OUTPUT_TRANSFORM_180:
                    bx = bw - 1 - ux;
                    by = bh - 1 - uy;
                    break;
                case WL_OUTPUT_TRANSFORM_270:
                    bx = bw - 1 - uy;
                    by = ux;
                    break;
                case WL_OUTPUT_TRANSFORM_FLIPPED:
                    bx = bw - 1 - ux;
                    by = uy;
                    break;
                case WL_OUTPUT_TRANSFORM_FLIPPED_90:
                    bx = uy;
                    by = ux;
                    break;
                case WL_OUTPUT_TRANSFORM_FLIPPED_180:
                    bx = ux;
                    by = bh - 1 - uy;
                    break;
                case WL_OUTPUT_TRANSFORM_FLIPPED_270:
                    bx = bw - 1 - uy;
                    by = bh - 1 - ux;
                    break;
                default:
                    bx = ux;
                    by = uy;
                    break;
            }
            uint32_t ry = raw_y_inv ? (bh - 1 - by) : by;
            const uint32_t *srow = (const uint32_t *)(raw + (size_t)ry * bstride);
            drow[ux] = srow[bx];
        }
    }

    *src_out = st->rot_buf;
    *w_out = uw;
    *h_out = uh;
    *stride_out = uw * 4;
    *y_inv_out = false;
    return true;
}

static bool capture_shm_frame(AppState *st, int overlay_cursor, uint64_t *cap_epoch_out,
                              uint64_t *t0_out, uint64_t *t1_out, int *tj_pf_out, bool *is_bgrx_out) {
    if (!st->screencopy_mgr || !st->output) {
        reply_error("no_screencopy");
        return false;
    }
    if (!st->tj) {
        reply_error("no_turbojpeg");
        return false;
    }
    *t0_out = now_us();
    *cap_epoch_out = epoch_ms();
    st->cap_done = false;
    st->cap_failed = false;
    st->cap_pending_copy = false;
    st->cap_flags = 0;

    struct zwlr_screencopy_frame_v1 *frame =
        zwlr_screencopy_manager_v1_capture_output(st->screencopy_mgr, overlay_cursor ? 1 : 0, st->output);
    if (!frame) {
        reply_error("capture_failed");
        return false;
    }
    zwlr_screencopy_frame_v1_add_listener(frame, &sc_listener, st);

    if (!wait_wayland(st->display, &st->cap_done, &st->cap_failed)) {
        st->cap_failed = true;
    }
    zwlr_screencopy_frame_v1_destroy(frame);
    *t1_out = now_us();

    if (st->cap_failed || !st->cap_done || !st->shm_data) {
        reply_error("capture_failed");
        return false;
    }
    if (!shm_format_to_tjpf(st->buf_format, tj_pf_out, is_bgrx_out)) {
        reply_error("unsupported_shm_format");
        return false;
    }
    return true;
}

static bool compress_with_cache(AppState *st, uint32_t dw, uint32_t dh, int rx, int ry,
                                bool is_region, int tj_pf, int quality, size_t need, uint64_t fhash) {
    /* O(1) hash pre-filter before exact memcmp so changed frames skip full-buffer compare. */
    JpegCache *c = &st->cache;
    bool reuse = c->jpeg && c->pixels && c->fhash == fhash && c->w == dw && c->h == dh &&
        c->rx == rx && c->ry == ry && c->is_region == is_region &&
        c->format == tj_pf && c->quality == quality &&
        memcmp(st->work_buf, c->pixels, need) == 0;
    if (reuse) return true;

    unsigned char *jpeg = NULL;
    unsigned long size = 0;
    int rc = tjCompress2(st->tj, st->work_buf, (int)dw, 0, (int)dh, tj_pf,
                         &jpeg, &size, TJSAMP_420, quality, TJFLAG_FASTDCT);
    if (rc != 0 || !jpeg) {
        if (jpeg) tjFree(jpeg);
        reply_error("jpeg_failed");
        return false;
    }
    if (c->jpeg) tjFree(c->jpeg);
    c->jpeg = jpeg;
    c->jpeg_size = size;
    c->fhash = fhash;
    c->w = dw;
    c->h = dh;
    c->rx = rx;
    c->ry = ry;
    c->is_region = is_region;
    c->format = tj_pf;
    c->quality = quality;

    uint8_t *pixels = st->work_buf;
    size_t capacity = st->work_buf_cap;
    st->work_buf = c->pixels;
    st->work_buf_cap = c->pixels_cap;
    c->pixels = pixels;
    c->pixels_cap = capacity;
    return true;
}

static inline uint32_t avg_px(uint32_t a, uint32_t b) {
    return (((a ^ b) >> 1) & 0x7f7f7f7fU) + (a & b);
}

static void downscale_2to1(const uint8_t *src, uint32_t sh, uint32_t stride,
                           uint32_t *dst, uint32_t dw, uint32_t dh, bool y_inv) {
    for (uint32_t oy = 0; oy < dh; oy++) {
        uint32_t y0 = oy * 2;
        uint32_t y1 = y0 + 1;
        if (y_inv) { y0 = sh - 1 - y0; y1 = sh - 1 - y1; }
        const uint32_t *r0 = (const uint32_t *)(src + (size_t)y0 * stride);
        const uint32_t *r1 = (const uint32_t *)(src + (size_t)y1 * stride);
        uint32_t *drow = dst + (size_t)oy * dw;
        for (uint32_t ox = 0; ox < dw; ox++) {
            uint32_t ix = ox * 2;
            uint32_t top = avg_px(r0[ix], r0[ix + 1]);
            uint32_t bot = avg_px(r1[ix], r1[ix + 1]);
            drow[ox] = avg_px(top, bot);
        }
    }
}

/* Fast 3:2 SWAR downscaler using an overlapping 2x2 box approximation (1-2-1-like
 * center-weighted SWAR averages rather than exact 4/9+2/9+2/9+1/9 area weights).
 * Trades exact 3:2 box-filter coefficients for branchless bit-shift speed (~0.7ms at 1080p). */
static void downscale_3to2(const uint8_t *src, uint32_t sh, uint32_t stride,
                           uint32_t *dst, uint32_t dw, uint32_t dh, bool y_inv) {
    for (uint32_t oy = 0; oy < dh; oy += 2) {
        uint32_t y0 = (oy >> 1) * 3;
        uint32_t y1 = y0 + 1;
        uint32_t y2 = y0 + 2;
        if (y_inv) { y0 = sh - 1 - y0; y1 = sh - 1 - y1; y2 = sh - 1 - y2; }
        const uint32_t *r0 = (const uint32_t *)(src + (size_t)y0 * stride);
        const uint32_t *r1 = (const uint32_t *)(src + (size_t)y1 * stride);
        const uint32_t *r2 = (const uint32_t *)(src + (size_t)y2 * stride);
        uint32_t *d0 = dst + (size_t)oy * dw;
        uint32_t *d1 = d0 + dw;
        for (uint32_t ox = 0; ox < dw; ox += 2) {
            uint32_t ix = (ox >> 1) * 3;
            uint32_t t0 = avg_px(r0[ix], r0[ix + 1]);
            uint32_t t1 = avg_px(r0[ix + 1], r0[ix + 2]);
            uint32_t m0 = avg_px(r1[ix], r1[ix + 1]);
            uint32_t m1 = avg_px(r1[ix + 1], r1[ix + 2]);
            uint32_t n0 = avg_px(r2[ix], r2[ix + 1]);
            uint32_t n1 = avg_px(r2[ix + 1], r2[ix + 2]);
            d0[ox]     = avg_px(t0, m0);
            d0[ox + 1] = avg_px(t1, m1);
            d1[ox]     = avg_px(m0, n0);
            d1[ox + 1] = avg_px(m1, n1);
        }
    }
}

static void free_raw_shm(AppState *st) {
    if (st->raw_shm_data && st->raw_shm_data != MAP_FAILED) {
        munmap(st->raw_shm_data, st->raw_shm_cap);
        st->raw_shm_data = NULL;
    }
    if (st->raw_shm_fd >= 0) {
        close(st->raw_shm_fd);
        st->raw_shm_fd = -1;
    }
    st->raw_shm_cap = 0;
    if (st->raw_shm_name[0] != '\0') {
        shm_unlink(st->raw_shm_name);
        st->raw_shm_name[0] = '\0';
    }
    g_raw_shm_name[0] = '\0';
}

static inline bool mul_overflow_size(size_t a, size_t b, size_t *out) {
    return __builtin_mul_overflow(a, b, out);
}

static bool allocate_shm_fd(int fd, size_t need) {
    int rc = posix_fallocate(fd, 0, (off_t)need);
    if (rc == 0) return true;
    if (rc == EOPNOTSUPP || rc == EINVAL) {
        return ftruncate(fd, (off_t)need) == 0;
    }
    return false;
}

static bool ensure_raw_shm(AppState *st, size_t need) {
    if (need == 0 || need > (size_t)INT32_MAX) return false;
    if (st->raw_shm_data && st->raw_shm_data != MAP_FAILED && need <= st->raw_shm_cap) {
        return true;
    }
    if (st->raw_shm_fd >= 0) {
        if (st->raw_shm_data && st->raw_shm_data != MAP_FAILED) {
            munmap(st->raw_shm_data, st->raw_shm_cap);
            st->raw_shm_data = NULL;
        }
        st->raw_shm_cap = 0;
        if (!allocate_shm_fd(st->raw_shm_fd, need)) {
            free_raw_shm(st);
            return false;
        }
        void *data = mmap(NULL, need, PROT_READ | PROT_WRITE, MAP_SHARED, st->raw_shm_fd, 0);
        if (data == MAP_FAILED) {
            free_raw_shm(st);
            return false;
        }
        st->raw_shm_data = data;
        st->raw_shm_cap = need;
        return true;
    }

    snprintf(st->raw_shm_name, sizeof(st->raw_shm_name), "/seatbox-raw-%ld", (long)getpid());
    (void)shm_unlink(st->raw_shm_name);
    int fd = shm_open(st->raw_shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        st->raw_shm_name[0] = '\0';
        return false;
    }
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    snprintf(g_raw_shm_name, sizeof(g_raw_shm_name), "%s", st->raw_shm_name);
    if (!allocate_shm_fd(fd, need)) {
        close(fd);
        shm_unlink(st->raw_shm_name);
        st->raw_shm_name[0] = '\0';
        g_raw_shm_name[0] = '\0';
        return false;
    }
    void *data = mmap(NULL, need, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) {
        close(fd);
        shm_unlink(st->raw_shm_name);
        st->raw_shm_name[0] = '\0';
        g_raw_shm_name[0] = '\0';
        return false;
    }
    st->raw_shm_fd = fd;
    st->raw_shm_data = data;
    st->raw_shm_cap = need;
    return true;
}

static void pack_xrgb_to_rgb24(const uint8_t *src, uint32_t sh, uint32_t stride,
                               uint8_t *dst, uint32_t w, uint32_t h,
                               bool y_inv, bool is_bgrx) {
    for (uint32_t y = 0; y < h; y++) {
        uint32_t sy = y_inv ? (sh - 1 - y) : y;
        const uint8_t *srow = src + (size_t)sy * stride;
        uint8_t *drow = dst + (size_t)y * (size_t)w * 3;
        if (is_bgrx) {
            for (uint32_t x = 0; x < w; x++) {
                const uint8_t *p = srow + (size_t)x * 4;
                drow[0] = p[2];
                drow[1] = p[1];
                drow[2] = p[0];
                drow += 3;
            }
        } else {
            for (uint32_t x = 0; x < w; x++) {
                const uint8_t *p = srow + (size_t)x * 4;
                drow[0] = p[0];
                drow[1] = p[1];
                drow[2] = p[2];
                drow += 3;
            }
        }
    }
}

/* ---------- Zero-Copy POSIX SHM Raw RGB24 Capture (CAP_RAW) ---------- */
static void handle_capture_raw(AppState *st, double scale, int overlay_cursor) {
    if (!isfinite(scale) || scale <= 0.05 || scale > 1.0) scale = 1.0;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    const uint8_t *src = NULL;
    uint32_t sw = 0, sh = 0, stride = 0;
    bool y_inv = false;
    if (!prepare_upright_frame(st, &src, &sw, &sh, &stride, &y_inv)) return;

    uint32_t lw = st->logical_w > 0 ? st->logical_w : (st->out_w > 0 ? st->out_w : sw);
    uint32_t lh = st->logical_h > 0 ? st->logical_h : (st->out_h > 0 ? st->out_h : sh);

    uint32_t dw = (uint32_t)(sw * scale + 0.5);
    uint32_t dh = (uint32_t)(sh * scale + 0.5);
    if (dw < 16) dw = 16;
    if (dh < 16) dh = 16;

    size_t row_rgb = 0, rgb_bytes = 0;
    if (mul_overflow_size((size_t)dw, 3, &row_rgb) || mul_overflow_size(row_rgb, (size_t)dh, &rgb_bytes)) {
        reply_error("oom");
        return;
    }
    if (!ensure_raw_shm(st, rgb_bytes)) {
        reply_error("shm_alloc_failed");
        return;
    }

    if (dw == sw && dh == sh) {
        pack_xrgb_to_rgb24(src, sh, stride, (uint8_t *)st->raw_shm_data, dw, dh, y_inv, is_bgrx);
    } else {
        size_t row_rgba = 0, work_need = 0;
        if (mul_overflow_size((size_t)dw, 4, &row_rgba) || mul_overflow_size(row_rgba, (size_t)dh, &work_need)) {
            reply_error("oom");
            return;
        }
        if (!ensure_work_buf(st, work_need)) {
            reply_error("oom");
            return;
        }
        uint32_t *dst32 = (uint32_t *)st->work_buf;
        if ((uint64_t)sw * 2 == (uint64_t)dw * 3 && (uint64_t)sh * 2 == (uint64_t)dh * 3 &&
            (dw & 1) == 0 && (dh & 1) == 0) {
            downscale_3to2(src, sh, stride, dst32, dw, dh, y_inv);
        } else if ((uint64_t)sw == (uint64_t)dw * 2 && (uint64_t)sh == (uint64_t)dh * 2) {
            downscale_2to1(src, sh, stride, dst32, dw, dh, y_inv);
        } else {
            uint64_t x_step = ((uint64_t)sw << 16) / dw;
            uint64_t y_step = ((uint64_t)sh << 16) / dh;
            for (uint32_t y = 0; y < dh; y++) {
                uint32_t sy = (uint32_t)((y * y_step) >> 16);
                if (sy >= sh) sy = sh - 1;
                if (y_inv) sy = sh - 1 - sy;
                const uint32_t *srow = (const uint32_t *)(src + (size_t)sy * stride);
                uint32_t *drow = dst32 + (size_t)y * dw;
                uint64_t sx_fp = 0;
                for (uint32_t x = 0; x < dw; x++) {
                    drow[x] = srow[sx_fp >> 16];
                    sx_fp += x_step;
                }
            }
        }
        pack_xrgb_to_rgb24(st->work_buf, dh, dw * 4, (uint8_t *)st->raw_shm_data, dw, dh, false, is_bgrx);
    }

    uint64_t t2 = now_us();
    char out_esc[256];
    json_escape_str(st->out_name, out_esc, sizeof(out_esc));
    printf("{\"ok\":true,\"shm\":\"%s\",\"w\":%u,\"h\":%u,\"bytes\":%zu,\"ts_ms\":%" PRIu64 ","
           "\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
           "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"cap_ms\":%.2f,\"conv_ms\":%.2f}\n",
           st->raw_shm_name, dw, dh, rgb_bytes, cap_epoch,
           sw, sh, st->out_w, st->out_h,
           lw, lh, st->logical_x, st->logical_y,
           st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
           (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
    fflush(stdout);
}

/* ---------- Capture + Downscale + Composite + TurboJPEG ---------- */
static void handle_capture(AppState *st, double scale, int quality, int cur_x, int cur_y, int overlay_cursor) {
    if (!isfinite(scale) || scale <= 0.05 || scale > 1.0) scale = 0.6667;
    if (quality < 10 || quality > 100) quality = 75;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    const uint8_t *src = NULL;
    uint32_t sw = 0, sh = 0, stride = 0;
    bool y_inv = false;
    if (!prepare_upright_frame(st, &src, &sw, &sh, &stride, &y_inv)) return;

    uint32_t lw = st->logical_w > 0 ? st->logical_w : (st->out_w > 0 ? st->out_w : sw);
    uint32_t lh = st->logical_h > 0 ? st->logical_h : (st->out_h > 0 ? st->out_h : sh);

    uint32_t dw = (uint32_t)(sw * scale + 0.5);
    uint32_t dh = (uint32_t)(sh * scale + 0.5);
    if (dw < 16) dw = 16;
    if (dh < 16) dh = 16;

    size_t need = (size_t)dw * (size_t)dh * 4;
    if (!ensure_work_buf(st, need)) {
        reply_error("oom");
        return;
    }

    uint32_t *dst32 = (uint32_t *)st->work_buf;
    if (dw == sw && dh == sh) {
        /* 1:1 native-resolution fast copy (SIMD memcpy instead of fixed-point pixel loop). */
        size_t row_bytes = (size_t)sw * 4;
        if (!y_inv && stride == row_bytes) {
            memcpy(st->work_buf, src, need);
        } else {
            for (uint32_t y = 0; y < dh; y++) {
                uint32_t sy = y_inv ? (sh - 1 - y) : y;
                memcpy(st->work_buf + (size_t)y * row_bytes, src + (size_t)sy * stride, row_bytes);
            }
        }
    } else if ((uint64_t)sw * 2 == (uint64_t)dw * 3 && (uint64_t)sh * 2 == (uint64_t)dh * 3 &&
        (dw & 1) == 0 && (dh & 1) == 0) {
        /* Fast 3:2 overlapping-2x2 SWAR approximation (1920x1080 -> 1280x720 at ~0.7ms). */
        downscale_3to2(src, sh, stride, dst32, dw, dh, y_inv);
    } else if ((uint64_t)sw == (uint64_t)dw * 2 && (uint64_t)sh == (uint64_t)dh * 2) {
        downscale_2to1(src, sh, stride, dst32, dw, dh, y_inv);
    } else {
        uint64_t x_step = ((uint64_t)sw << 16) / dw;
        uint64_t y_step = ((uint64_t)sh << 16) / dh;
        for (uint32_t y = 0; y < dh; y++) {
            uint32_t sy = (uint32_t)((y * y_step) >> 16);
            if (sy >= sh) sy = sh - 1;
            if (y_inv) sy = sh - 1 - sy;
            const uint32_t *srow = (const uint32_t *)(src + (size_t)sy * stride);
            uint32_t *drow = dst32 + (size_t)y * dw;
            uint64_t sx_fp = 0;
            for (uint32_t x = 0; x < dw; x++) {
                drow[x] = srow[sx_fp >> 16];
                sx_fp += x_step;
            }
        }
    }

    uint64_t fhash = fast_frame_hash(st->work_buf, need);
    uint64_t cache_hash = fhash;

    if (cur_x >= 0 && cur_y >= 0 && lw > 0 && lh > 0) {
        int scx = (int)((double)cur_x * dw / (double)lw + 0.5);
        int scy = (int)((double)cur_y * dh / (double)lh + 0.5);
        composite_cursor(st->work_buf, dw, dh, scx, scy, is_bgrx);
        cache_hash ^= ((uint64_t)(uint32_t)scx << 32) | (uint64_t)(uint32_t)scy;
    }

    if (!compress_with_cache(st, dw, dh, 0, 0, false, tj_pf, quality, need, cache_hash)) return;
    uint64_t t2 = now_us();
    char out_esc[256];
    json_escape_str(st->out_name, out_esc, sizeof(out_esc));
    printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
           "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           dw, dh, sw, sh, st->out_w, st->out_h,
           lw, lh, st->logical_x, st->logical_y,
           st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, fhash, st->cache.jpeg_size);
    fwrite(st->cache.jpeg, 1, st->cache.jpeg_size, stdout);
    fflush(stdout);
}

/* ---------- Native 1:1 Region Crop + TurboJPEG ---------- */
static void handle_capture_region(AppState *st, int rx, int ry, int rw, int rh,
                                  int quality, int cur_x, int cur_y, int overlay_cursor) {
    if (quality < 10 || quality > 100) quality = 85;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    const uint8_t *src = NULL;
    uint32_t sw = 0, sh = 0, stride = 0;
    bool y_inv = false;
    if (!prepare_upright_frame(st, &src, &sw, &sh, &stride, &y_inv)) return;

    uint32_t lw = st->logical_w > 0 ? st->logical_w : (st->out_w > 0 ? st->out_w : sw);
    uint32_t lh = st->logical_h > 0 ? st->logical_h : (st->out_h > 0 ? st->out_h : sh);

    /* Map logical output region coordinates into upright buffer pixels on HiDPI/fractional outputs. */
    int bx = rx, by = ry, bw = rw, bh = rh;
    if (lw > 0 && lh > 0 && (lw != sw || lh != sh)) {
        bx = (int)llround((double)rx * (double)sw / (double)lw);
        by = (int)llround((double)ry * (double)sh / (double)lh);
        bw = (int)llround((double)rw * (double)sw / (double)lw);
        bh = (int)llround((double)rh * (double)sh / (double)lh);
    }

    if (bx < 0) bx = 0;
    if (by < 0) by = 0;
    if ((uint32_t)bx >= sw) bx = (int)sw - 1;
    if ((uint32_t)by >= sh) by = (int)sh - 1;
    if (bw < 16) bw = 16;
    if (bh < 16) bh = 16;
    /* Overflow-safe clamp against frame boundaries. */
    if (bw > (int)sw - bx) bw = (int)sw - bx;
    if (bh > (int)sh - by) bh = (int)sh - by;

    uint32_t dw = (uint32_t)bw;
    uint32_t dh = (uint32_t)bh;
    size_t need = (size_t)dw * (size_t)dh * 4;
    if (!ensure_work_buf(st, need)) {
        reply_error("oom");
        return;
    }

    for (uint32_t y = 0; y < dh; y++) {
        uint32_t sy = (uint32_t)by + y;
        if (y_inv) sy = sh - 1 - sy;
        memcpy(st->work_buf + (size_t)y * dw * 4, src + (size_t)sy * stride + (size_t)bx * 4, (size_t)dw * 4);
    }

    uint64_t fhash = fast_frame_hash(st->work_buf, need);
    uint64_t cache_hash = fhash;
    if (cur_x >= 0 && cur_y >= 0 && lw > 0 && lh > 0) {
        /* Map logical output coordinates to upright buffer pixels for HiDPI/rotated outputs. */
        int bcx = (int)((double)cur_x * sw / (double)lw + 0.5);
        int bcy = (int)((double)cur_y * sh / (double)lh + 0.5);
        if (bcx >= bx && bcx < bx + (int)dw && bcy >= by && bcy < by + (int)dh) {
            composite_cursor(st->work_buf, dw, dh, bcx - bx, bcy - by, is_bgrx);
            cache_hash ^= ((uint64_t)(uint32_t)(bcx - bx) << 32) | (uint64_t)(uint32_t)(bcy - by);
        }
    }

    if (!compress_with_cache(st, dw, dh, bx, by, true, tj_pf, quality, need, cache_hash)) return;
    uint64_t t2 = now_us();
    char out_esc[256];
    json_escape_str(st->out_name, out_esc, sizeof(out_esc));
    printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"rx\":%d,\"ry\":%d,\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
           "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           dw, dh, rx, ry, sw, sh, st->out_w, st->out_h,
           lw, lh, st->logical_x, st->logical_y,
           st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, fhash, st->cache.jpeg_size);
    fwrite(st->cache.jpeg, 1, st->cache.jpeg_size, stdout);
    fflush(stdout);
}

/* Alignment-safe 64-bit word scan for dirty x-bounds on a single RGBA row.
 * Uses memcpy so odd-width strides (4-byte aligned, not 8-byte aligned) are UBSan-clean. */
static void scan_diff_row_bounds(const uint8_t *cur_row, const uint8_t *prev_row, uint32_t sw,
                                 uint32_t *min_x_io, uint32_t *max_x_io) {
    uint32_t min_x = *min_x_io;
    uint32_t max_x = *max_x_io;
    uint32_t n_u64 = sw / 2;
    bool odd_tail = (sw & 1U) != 0;

    /* 64-bit word scan from left up to current min_x */
    uint32_t left_lim = (min_x + 1) / 2;
    if (left_lim > n_u64) left_lim = n_u64;
    for (uint32_t i = 0; i < left_lim; i++) {
        uint64_t cw, pw;
        memcpy(&cw, cur_row + (size_t)i * 8, 8);
        memcpy(&pw, prev_row + (size_t)i * 8, 8);
        if (cw != pw) {
            uint32_t px = i * 2;
            uint32_t cpx, ppx;
            memcpy(&cpx, cur_row + (size_t)px * 4, 4);
            memcpy(&ppx, prev_row + (size_t)px * 4, 4);
            if (cpx == ppx && px + 1 < sw) px++;
            if (px < min_x) min_x = px;
            break;
        }
    }
    if (odd_tail && min_x == sw) {
        uint32_t cpx, ppx;
        memcpy(&cpx, cur_row + (size_t)(sw - 1) * 4, 4);
        memcpy(&ppx, prev_row + (size_t)(sw - 1) * 4, 4);
        if (cpx != ppx) min_x = sw - 1;
    }

    /* 64-bit word scan from right down to current max_x */
    if (odd_tail && max_x < sw - 1) {
        uint32_t cpx, ppx;
        memcpy(&cpx, cur_row + (size_t)(sw - 1) * 4, 4);
        memcpy(&ppx, prev_row + (size_t)(sw - 1) * 4, 4);
        if (cpx != ppx) max_x = sw - 1;
    }
    if (max_x < sw - 1) {
        uint32_t right_stop = max_x / 2;
        for (uint32_t i = n_u64; i > right_stop; i--) {
            uint32_t idx = i - 1;
            uint64_t cw, pw;
            memcpy(&cw, cur_row + (size_t)idx * 8, 8);
            memcpy(&pw, prev_row + (size_t)idx * 8, 8);
            if (cw != pw) {
                uint32_t px = idx * 2 + 1;
                if (px >= sw) {
                    px = idx * 2;
                } else {
                    uint32_t cpx, ppx;
                    memcpy(&cpx, cur_row + (size_t)px * 4, 4);
                    memcpy(&ppx, prev_row + (size_t)px * 4, 4);
                    if (cpx == ppx) px = idx * 2;
                }
                if (px > max_x) max_x = px;
                break;
            }
        }
    }

    *min_x_io = min_x;
    *max_x_io = max_x;
}

/* ---------- Native Dirty-Rect Diff Capture (CAP_DIFF) ---------- */
static void handle_capture_diff(AppState *st, int quality, int cur_x, int cur_y,
                                int overlay_cursor, const char *prev_hash_str) {
    if (quality < 10 || quality > 100) quality = 80;

    uint64_t t0 = 0, t1 = 0, cap_epoch = 0;
    int tj_pf = 0;
    bool is_bgrx = false;
    if (!capture_shm_frame(st, overlay_cursor, &cap_epoch, &t0, &t1, &tj_pf, &is_bgrx)) return;

    const uint8_t *src = NULL;
    uint32_t sw = 0, sh = 0, stride = 0;
    bool y_inv = false;
    if (!prepare_upright_frame(st, &src, &sw, &sh, &stride, &y_inv)) return;

    if (sw == 0 || sh == 0 || (size_t)sh > SIZE_MAX / ((size_t)sw * 4)) {
        reply_error("oom");
        return;
    }
    size_t row_bytes = (size_t)sw * 4;
    size_t frame_bytes = row_bytes * (size_t)sh;
    if (!ensure_prev_diff_buf(st, frame_bytes)) {
        reply_error("oom");
        return;
    }

    uint32_t lw = st->logical_w > 0 ? st->logical_w : (st->out_w > 0 ? st->out_w : sw);
    uint32_t lh = st->logical_h > 0 ? st->logical_h : (st->out_h > 0 ? st->out_h : sh);

    bool hash_matches = true;
    if (prev_hash_str && prev_hash_str[0] != '\0') {
        char *end = NULL;
        errno = 0;
        unsigned long long want = strtoull(prev_hash_str, &end, 16);
        if (errno != 0 || end == prev_hash_str || *end != '\0' || !st->prev_diff_valid ||
            (uint64_t)want != st->prev_diff_hash) {
            hash_matches = false;
        }
    }

    bool can_diff = st->prev_diff_valid && st->prev_diff_w == sw && st->prev_diff_h == sh &&
                    st->prev_diff_geom_seq == st->geom_seq && hash_matches;

    bool changed = true;
    bool full_frame = false;
    uint32_t bx = 0, by = 0, bw = sw, bh = sh;
    uint64_t cur_hash = 0;

    if (!can_diff) {
        full_frame = true;
    } else {
        uint32_t min_x = sw, min_y = sh, max_x = 0, max_y = 0;
        bool any_diff = false;

        for (uint32_t y = 0; y < sh; y++) {
            uint32_t sy = y_inv ? (sh - 1 - y) : y;
            const uint8_t *cur_row = src + (size_t)sy * stride;
            const uint8_t *prev_row = st->prev_diff_pixels + (size_t)y * row_bytes;
            if (memcmp(cur_row, prev_row, row_bytes) == 0) continue;

            if (!any_diff) {
                min_y = y;
                any_diff = true;
            }
            max_y = y;

            scan_diff_row_bounds(cur_row, prev_row, sw, &min_x, &max_x);
        }

        if (!any_diff) {
            changed = false;
            cur_hash = st->prev_diff_hash;
            uint64_t t2 = now_us();
            char out_esc[256];
            json_escape_str(st->out_name, out_esc, sizeof(out_esc));
            printf("{\"ok\":true,\"changed\":false,\"full_frame\":false,\"w\":0,\"h\":0,"
                   "\"bbox\":[0,0,0,0],\"logical_bbox\":[0,0,0,0],"
                   "\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
                   "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
                   "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
                   "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":0}\n",
                   sw, sh, st->out_w, st->out_h,
                   lw, lh, st->logical_x, st->logical_y,
                   st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
                   cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, cur_hash);
            fflush(stdout);
            return;
        }

        /* Pad dirty bounding box by 8px on each side and clamp to frame bounds. */
        uint32_t x0 = (min_x > 8) ? (min_x - 8) : 0;
        uint32_t y0 = (min_y > 8) ? (min_y - 8) : 0;
        uint32_t x1 = (max_x + 9 < sw) ? (max_x + 9) : sw;
        uint32_t y1 = (max_y + 9 < sh) ? (max_y + 9) : sh;
        bw = x1 - x0;
        bh = y1 - y0;
        if (bw < 16 && sw >= 16) {
            uint32_t need_x = 16 - bw;
            uint32_t shift_l = need_x / 2;
            x0 = (x0 > shift_l) ? (x0 - shift_l) : 0;
            bw = (x0 + 16 <= sw) ? 16 : (sw - x0);
        }
        if (bh < 16 && sh >= 16) {
            uint32_t need_y = 16 - bh;
            uint32_t shift_u = need_y / 2;
            y0 = (y0 > shift_u) ? (y0 - shift_u) : 0;
            bh = (y0 + 16 <= sh) ? 16 : (sh - y0);
        }
        bx = x0;
        by = y0;

        /* If >65% of screen area changed, promote to full frame. */
        double area_ratio = ((double)bw * (double)bh) / ((double)sw * (double)sh);
        if (area_ratio > 0.65) {
            bx = 0;
            by = 0;
            bw = sw;
            bh = sh;
            full_frame = true;
        }
    }

    size_t need = (size_t)bw * (size_t)bh * 4;
    if (!ensure_work_buf(st, need)) {
        reply_error("oom");
        return;
    }

    for (uint32_t y = 0; y < bh; y++) {
        uint32_t sy = y_inv ? (sh - 1 - (by + y)) : (by + y);
        memcpy(st->work_buf + (size_t)y * bw * 4,
               src + (size_t)sy * stride + (size_t)bx * 4,
               (size_t)bw * 4);
    }

    uint64_t crop_hash = fast_frame_hash(st->work_buf, need);
    uint64_t diff_cache_hash = crop_hash;
    if (cur_x >= 0 && cur_y >= 0 && lw > 0 && lh > 0) {
        int bcx = (int)((double)cur_x * sw / (double)lw + 0.5);
        int bcy = (int)((double)cur_y * sh / (double)lh + 0.5);
        if (bcx >= (int)bx && bcx < (int)(bx + bw) && bcy >= (int)by && bcy < (int)(by + bh)) {
            composite_cursor(st->work_buf, bw, bh, bcx - (int)bx, bcy - (int)by, is_bgrx);
            diff_cache_hash ^= ((uint64_t)(uint32_t)(bcx - (int)bx) << 32) | (uint64_t)(uint32_t)(bcy - (int)by);
        }
    }

    if (!compress_with_cache(st, bw, bh, (int)bx, (int)by, !full_frame, tj_pf, quality, need, diff_cache_hash)) return;

    /* Publish the new baseline only after encoding succeeds so errors never desync CAP_DIFF. */
    if (full_frame) {
        for (uint32_t y = 0; y < sh; y++) {
            uint32_t sy = y_inv ? (sh - 1 - y) : y;
            memcpy(st->prev_diff_pixels + (size_t)y * row_bytes, src + (size_t)sy * stride, row_bytes);
        }
    } else {
        for (uint32_t y = 0; y < bh; y++) {
            uint32_t sy = y_inv ? (sh - 1 - (by + y)) : (by + y);
            memcpy(st->prev_diff_pixels + (size_t)(by + y) * row_bytes + (size_t)bx * 4,
                   src + (size_t)sy * stride + (size_t)bx * 4,
                   (size_t)bw * 4);
        }
    }
    cur_hash = fast_frame_hash(st->prev_diff_pixels, frame_bytes);
    st->prev_diff_w = sw;
    st->prev_diff_h = sh;
    st->prev_diff_geom_seq = st->geom_seq;
    st->prev_diff_hash = cur_hash;
    st->prev_diff_valid = true;

    int lbx = (lw == sw) ? (int)bx : (int)llround((double)bx * (double)lw / (double)sw);
    int lby = (lh == sh) ? (int)by : (int)llround((double)by * (double)lh / (double)sh);
    int lbw = (lw == sw) ? (int)bw : (int)llround((double)bw * (double)lw / (double)sw);
    int lbh = (lh == sh) ? (int)bh : (int)llround((double)bh * (double)lh / (double)sh);

    uint64_t t2 = now_us();
    char out_esc[256];
    json_escape_str(st->out_name, out_esc, sizeof(out_esc));
    printf("{\"ok\":true,\"changed\":%s,\"full_frame\":%s,\"w\":%u,\"h\":%u,"
           "\"bbox\":[%u,%u,%u,%u],\"logical_bbox\":[%d,%d,%d,%d],"
           "\"src_w\":%u,\"src_h\":%u,\"out_w\":%u,\"out_h\":%u,"
           "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
           "\"buf_w\":%u,\"buf_h\":%u,\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"geom_seq\":%" PRIu64 ","
           "\"ts_ms\":%" PRIu64 ",\"cap_ms\":%.2f,\"enc_ms\":%.2f,\"hash\":\"%016" PRIx64 "\",\"bytes\":%lu}\n",
           changed ? "true" : "false", full_frame ? "true" : "false", bw, bh,
           bx, by, bw, bh, lbx, lby, lbw, lbh,
           sw, sh, st->out_w, st->out_h,
           lw, lh, st->logical_x, st->logical_y,
           st->buf_w, st->buf_h, st->out_scale, st->out_transform, out_esc, st->geom_seq,
           cap_epoch, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, cur_hash, st->cache.jpeg_size);
    fwrite(st->cache.jpeg, 1, st->cache.jpeg_size, stdout);
    fflush(stdout);
}

#endif /* SEATBOX_WL_CAPTURE_H */
