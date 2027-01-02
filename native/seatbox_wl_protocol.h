#ifndef SEATBOX_WL_PROTOCOL_H
#define SEATBOX_WL_PROTOCOL_H

static void sync_active_output(AppState *st) {
    if (st->active_output >= 0 && st->active_output < MAX_OUTPUTS &&
        st->outputs[st->active_output].in_use) {
        OutputEntry *e = &st->outputs[st->active_output];
        uint32_t lw = 0, lh = 0;
        compute_logical_dims(e, &lw, &lh);
        int32_t lx = e->has_logical_size ? e->logical_x : e->x;
        int32_t ly = e->has_logical_size ? e->logical_y : e->y;
        bool changed = (st->output != e->wl || st->out_w != e->w || st->out_h != e->h ||
                        st->logical_w != lw || st->logical_h != lh ||
                        st->logical_x != lx || st->logical_y != ly ||
                        st->out_x != e->x || st->out_y != e->y ||
                        st->out_scale != e->scale || st->out_transform != e->transform ||
                        strncmp(st->out_name, e->name, sizeof(st->out_name) - 1) != 0);
        st->output = e->wl;
        st->out_w = e->w;
        st->out_h = e->h;
        st->logical_w = lw > 0 ? lw : e->w;
        st->logical_h = lh > 0 ? lh : e->h;
        st->logical_x = lx;
        st->logical_y = ly;
        st->out_x = e->x;
        st->out_y = e->y;
        st->out_scale = e->scale > 0 ? e->scale : 1;
        st->out_transform = e->transform;
        snprintf(st->out_name, sizeof(st->out_name), "%s", e->name);
        if (changed) {
            st->geom_seq++;
            invalidate_jpeg_cache(st);
        }
        return;
    }
    st->output = NULL;
    st->active_output = -1;
    st->out_w = 0;
    st->out_h = 0;
    st->logical_w = 0;
    st->logical_h = 0;
    st->logical_x = 0;
    st->logical_y = 0;
    st->out_x = 0;
    st->out_y = 0;
    st->out_scale = 1;
    st->out_transform = 0;
    st->out_name[0] = '\0';
    st->geom_seq++;
    invalidate_jpeg_cache(st);
}

static void xdg_out_logical_pos(void *d, struct zxdg_output_v1 *xo, int32_t x, int32_t y) {
    (void)xo;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (e->logical_x != x || e->logical_y != y) {
        e->logical_x = x;
        e->logical_y = y;
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void xdg_out_logical_size(void *d, struct zxdg_output_v1 *xo, int32_t w, int32_t h) {
    (void)xo;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (w > 0 && h > 0) {
        e->logical_w = (uint32_t)w;
        e->logical_h = (uint32_t)h;
        e->has_logical_size = true;
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void xdg_out_done(void *d, struct zxdg_output_v1 *xo) { (void)d; (void)xo; }
static void xdg_out_name(void *d, struct zxdg_output_v1 *xo, const char *n) {
    (void)xo;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (n && strncmp(e->name, n, sizeof(e->name) - 1) != 0) {
        snprintf(e->name, sizeof(e->name), "%s", n);
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void xdg_out_desc(void *d, struct zxdg_output_v1 *xo, const char *s) { (void)d; (void)xo; (void)s; }

static const struct zxdg_output_v1_listener xdg_output_listener = {
    .logical_position = xdg_out_logical_pos,
    .logical_size = xdg_out_logical_size,
    .done = xdg_out_done,
    .name = xdg_out_name,
    .description = xdg_out_desc,
};

static void bind_xdg_output(AppState *st, OutputEntry *e) {
    if (!st->xdg_out_mgr || !e->in_use || !e->wl || e->xdg) return;
    e->xdg = zxdg_output_manager_v1_get_xdg_output(st->xdg_out_mgr, e->wl);
    if (e->xdg) zxdg_output_v1_add_listener(e->xdg, &xdg_output_listener, e);
}

/* Reserve a slot before sending a press. Never emit input we cannot release. */
static bool track_held_code(uint32_t *arr, int *count, int cap, uint32_t code, bool down) {
    for (int i = 0; i < *count; i++) {
        if (arr[i] != code) continue;
        if (!down) arr[i] = arr[--(*count)];
        return true;
    }
    if (!down) return true;
    if (*count >= cap) return false;
    arr[(*count)++] = code;
    return true;
}

/* The default Wayland roundtrip has no timeout. Use one bounded dispatch
 * loop for bootstrap, output changes, input release, and screencopy. */
static bool wait_wayland(struct wl_display *display, const bool *done, const bool *failed) {
    const uint64_t deadline = now_ms() + 4000;
    for (;;) {
        if (wl_display_dispatch_pending(display) < 0 || (failed && *failed)) return false;
        if (*done) return true;
        uint64_t now = now_ms();
        if (g_stop_requested || now >= deadline) return false;
        if (wl_display_prepare_read(display) != 0) {
            if (errno != EAGAIN) return false;
            continue;
        }
        struct pollfd pfd = { .fd = wl_display_get_fd(display), .events = POLLIN };
        if (wl_display_flush(display) < 0) {
            if (errno != EAGAIN) {
                wl_display_cancel_read(display);
                return false;
            }
            pfd.events |= POLLOUT;
        }
        int rc = poll(&pfd, 1, (int)(deadline - now));
        if (rc > 0 && (pfd.revents & POLLIN)) {
            if (wl_display_read_events(display) < 0) return false;
        } else {
            bool retry = (rc < 0 && errno == EINTR) ||
                         (rc > 0 && (pfd.revents & POLLOUT) && !(pfd.revents & (POLLHUP | POLLERR)));
            wl_display_cancel_read(display);
            if (!retry) return false;
        }
    }
}

static void sync_done(void *data, struct wl_callback *callback, uint32_t serial) {
    (void)callback;
    (void)serial;
    *(bool *)data = true;
}

static bool sync_display(struct wl_display *display) {
    static const struct wl_callback_listener listener = { .done = sync_done };
    bool done = false;
    struct wl_callback *callback = wl_display_sync(display);
    if (!callback) return false;
    bool ok = wl_callback_add_listener(callback, &listener, &done) == 0 &&
              wait_wayland(display, &done, NULL);
    wl_callback_destroy(callback);
    return ok;
}

static bool flush_display(struct wl_display *display) {
    const uint64_t deadline = now_ms() + 1000;
    while (wl_display_flush(display) < 0) {
        if (errno != EAGAIN) return false;
        uint64_t now = now_ms();
        if (now >= deadline) return false;
        struct pollfd pfd = { .fd = wl_display_get_fd(display), .events = POLLOUT };
        int prc = poll(&pfd, 1, (int)(deadline - now));
        if (prc < 0 && errno == EINTR) continue;
        if (prc <= 0 || !(pfd.revents & POLLOUT)) return false;
    }
    return true;
}

static bool release_all_inputs(AppState *st, int *btns_out, int *keys_out, bool sync) {
    int nb = st->n_held_btns;
    int nk = st->n_held_keys;
    uint32_t ts = (uint32_t)now_ms();
    bool flushed = false;
    if (st->vptr && nb > 0) {
        for (int i = 0; i < nb; i++) {
            zwlr_virtual_pointer_v1_button(st->vptr, ts, st->held_btns[i], WL_POINTER_BUTTON_STATE_RELEASED);
        }
        zwlr_virtual_pointer_v1_frame(st->vptr);
        flushed = true;
    }
    st->n_held_btns = 0;
    if (st->vkbd && nk > 0) {
        for (int i = 0; i < nk; i++) {
            zwp_virtual_keyboard_v1_key(st->vkbd, ts, st->held_keys[i], WL_KEYBOARD_KEY_STATE_RELEASED);
        }
        flushed = true;
    }
    st->n_held_keys = 0;
    if (st->vkbd && (st->held_mods_dep || st->held_mods_lat || st->held_mods_loc || st->held_mods_grp)) {
        zwp_virtual_keyboard_v1_modifiers(st->vkbd, 0, 0, 0, 0);
        flushed = true;
    }
    st->held_mods_dep = st->held_mods_lat = st->held_mods_loc = st->held_mods_grp = 0;
    bool ok = true;
    if (flushed && st->display) {
        /* Output replacement can run inside a registry callback. Never dispatch
         * nested events there; requests remain ordered before pointer destroy. */
        ok = sync && !g_stop_requested ? sync_display(st->display) : flush_display(st->display);
    }
    if (btns_out) *btns_out = nb;
    if (keys_out) *keys_out = nk;
    return ok;
}

static void rebind_virtual_pointer(AppState *st) {
    if (!st->vptr_mgr) return;
    if (st->vptr) {
        if (st->n_held_btns > 0) (void)release_all_inputs(st, NULL, NULL, false);
        zwlr_virtual_pointer_v1_destroy(st->vptr);
        st->vptr = NULL;
    }
    if (st->vptr_ver >= 2 && st->output) {
        st->vptr = zwlr_virtual_pointer_manager_v1_create_virtual_pointer_with_output(st->vptr_mgr, st->seat, st->output);
    } else {
        st->vptr = zwlr_virtual_pointer_manager_v1_create_virtual_pointer(st->vptr_mgr, st->seat);
    }
}

static int count_outputs(const AppState *st) {
    int n = 0;
    for (int i = 0; i < MAX_OUTPUTS; i++) {
        if (st->outputs[i].in_use) n++;
    }
    return n;
}

/* ---------- wl_output listener ---------- */
static void out_geometry(void *d, struct wl_output *o, int32_t x, int32_t y,
                         int32_t pw, int32_t ph, int32_t sub, const char *mk,
                         const char *md, int32_t tr) {
    (void)o; (void)pw; (void)ph; (void)sub; (void)mk; (void)md;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (e->x != x || e->y != y || e->transform != tr) {
        e->x = x;
        e->y = y;
        e->transform = tr;
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void out_mode(void *d, struct wl_output *o, uint32_t flags,
                     int32_t w, int32_t h, int32_t refresh) {
    (void)o; (void)refresh;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if ((flags & WL_OUTPUT_MODE_CURRENT) && w > 0 && h > 0) {
        if (e->w != (uint32_t)w || e->h != (uint32_t)h) {
            e->w = (uint32_t)w;
            e->h = (uint32_t)h;
            if (st->output == e->wl) sync_active_output(st);
        }
    }
}
static void out_done(void *d, struct wl_output *o) { (void)d; (void)o; }
static void out_scale(void *d, struct wl_output *o, int32_t f) {
    (void)o;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (f > 0 && e->scale != f) {
        e->scale = f;
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void out_name(void *d, struct wl_output *o, const char *n) {
    (void)o;
    OutputEntry *e = (OutputEntry *)d;
    AppState *st = e->app;
    if (n && strncmp(e->name, n, sizeof(e->name) - 1) != 0) {
        snprintf(e->name, sizeof(e->name), "%s", n);
        if (st->output == e->wl) sync_active_output(st);
    }
}
static void out_desc(void *d, struct wl_output *o, const char *s) { (void)d; (void)o; (void)s; }

static void poll_wayland_events(AppState *st) {
    if (!st->display) return;
    wl_display_dispatch_pending(st->display);
    if (wl_display_prepare_read(st->display) == 0) {
        struct pollfd pfd = { .fd = wl_display_get_fd(st->display), .events = POLLIN, .revents = 0 };
        if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
            wl_display_read_events(st->display);
            wl_display_dispatch_pending(st->display);
        } else {
            wl_display_cancel_read(st->display);
        }
    }
}

static const struct wl_output_listener output_listener = {
    .geometry = out_geometry,
    .mode = out_mode,
    .done = out_done,
    .scale = out_scale,
    .name = out_name,
    .description = out_desc,
};

/* ---------- wl_registry listener ---------- */
static void reg_global(void *d, struct wl_registry *reg, uint32_t id,
                       const char *iface, uint32_t ver) {
    AppState *st = (AppState *)d;
    if (strcmp(iface, wl_shm_interface.name) == 0 && !st->shm) {
        st->shm = wl_registry_bind(reg, id, &wl_shm_interface, 1);
    } else if (strcmp(iface, wl_seat_interface.name) == 0 && !st->seat) {
        st->seat = wl_registry_bind(reg, id, &wl_seat_interface, 1);
    } else if (strcmp(iface, wl_output_interface.name) == 0) {
        int slot = -1;
        for (int i = 0; i < MAX_OUTPUTS; i++) {
            if (!st->outputs[i].in_use) { slot = i; break; }
        }
        if (slot >= 0) {
            uint32_t v = ver < 4 ? ver : 4;
            OutputEntry *e = &st->outputs[slot];
            memset(e, 0, sizeof(*e));
            e->app = st;
            e->reg_id = id;
            e->scale = 1;
            e->in_use = true;
            e->wl = wl_registry_bind(reg, id, &wl_output_interface, v);
            wl_output_add_listener(e->wl, &output_listener, e);
            bind_xdg_output(st, e);
            if (st->active_output < 0) {
                st->active_output = slot;
                sync_active_output(st);
                if (st->vptr) rebind_virtual_pointer(st);
            }
        }
    } else if (strcmp(iface, zxdg_output_manager_v1_interface.name) == 0 && !st->xdg_out_mgr) {
        uint32_t v = ver < 3 ? ver : 3;
        st->xdg_out_mgr = wl_registry_bind(reg, id, &zxdg_output_manager_v1_interface, v);
        for (int i = 0; i < MAX_OUTPUTS; i++) {
            bind_xdg_output(st, &st->outputs[i]);
        }
    } else if (strcmp(iface, zwlr_screencopy_manager_v1_interface.name) == 0 && !st->screencopy_mgr) {
        uint32_t v = ver < 3 ? ver : 3;
        st->screencopy_ver = v;
        st->screencopy_mgr = wl_registry_bind(reg, id, &zwlr_screencopy_manager_v1_interface, v);
    } else if (strcmp(iface, zwlr_virtual_pointer_manager_v1_interface.name) == 0 && !st->vptr_mgr) {
        uint32_t v = ver < 2 ? ver : 2;
        st->vptr_ver = v;
        st->vptr_mgr = wl_registry_bind(reg, id, &zwlr_virtual_pointer_manager_v1_interface, v);
    } else if (strcmp(iface, zwp_virtual_keyboard_manager_v1_interface.name) == 0 && !st->vkbd_mgr) {
        st->vkbd_mgr = wl_registry_bind(reg, id, &zwp_virtual_keyboard_manager_v1_interface, 1);
    }
}
static void reg_remove(void *d, struct wl_registry *reg, uint32_t id) {
    (void)reg;
    AppState *st = (AppState *)d;
    for (int i = 0; i < MAX_OUTPUTS; i++) {
        if (st->outputs[i].in_use && st->outputs[i].reg_id == id) {
            bool was_active = (st->active_output == i);
            if (st->outputs[i].xdg) zxdg_output_v1_destroy(st->outputs[i].xdg);
            if (st->outputs[i].wl) wl_output_destroy(st->outputs[i].wl);
            memset(&st->outputs[i], 0, sizeof(st->outputs[i]));
            if (was_active) {
                st->active_output = -1;
                for (int j = 0; j < MAX_OUTPUTS; j++) {
                    if (st->outputs[j].in_use) { st->active_output = j; break; }
                }
                sync_active_output(st);
                rebind_virtual_pointer(st);
            }
            return;
        }
    }
}
static const struct wl_registry_listener reg_listener = {
    .global = reg_global,
    .global_remove = reg_remove,
};

/* ---------- SHM buffer management ---------- */
static void free_shm_buffer(AppState *st) {
    if (st->shm_buf) { wl_buffer_destroy(st->shm_buf); st->shm_buf = NULL; }
    if (st->shm_pool) { wl_shm_pool_destroy(st->shm_pool); st->shm_pool = NULL; }
    if (st->shm_data && st->shm_data != MAP_FAILED) {
        munmap(st->shm_data, st->shm_size);
        st->shm_data = NULL;
    }
    if (st->shm_fd >= 0) { close(st->shm_fd); st->shm_fd = -1; }
    st->shm_size = 0;
    st->buf_w = st->buf_h = st->buf_stride = st->buf_format = 0;
}

static bool ensure_shm_buffer(AppState *st, uint32_t w, uint32_t h, uint32_t stride, uint32_t fmt) {
    if (st->shm_buf && st->buf_w == w && st->buf_h == h &&
        st->buf_stride == stride && st->buf_format == fmt) {
        return true;
    }
    if (w == 0 || h == 0 || stride < w * 4) return false;
    if ((size_t)h > SIZE_MAX / (size_t)stride) return false;
    size_t sz = (size_t)stride * (size_t)h;
    if (sz > (size_t)INT32_MAX) return false;

    free_shm_buffer(st);
    int fd = memfd_create("seatbox-shm", MFD_CLOEXEC);
    if (fd < 0) return false;
    if (ftruncate(fd, (off_t)sz) < 0) { close(fd); return false; }
    void *data = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) { close(fd); return false; }
    struct wl_shm_pool *pool = wl_shm_create_pool(st->shm, fd, (int32_t)sz);
    struct wl_buffer *buf = pool ? wl_shm_pool_create_buffer(pool, 0, (int32_t)w, (int32_t)h, (int32_t)stride, fmt) : NULL;
    if (!buf) {
        if (pool) wl_shm_pool_destroy(pool);
        munmap(data, sz);
        close(fd);
        return false;
    }
    st->shm_fd = fd;
    st->shm_data = data;
    st->shm_size = sz;
    st->shm_pool = pool;
    st->shm_buf = buf;
    st->buf_w = w;
    st->buf_h = h;
    st->buf_stride = stride;
    st->buf_format = fmt;
    return true;
}

static bool shm_format_to_tjpf(uint32_t fmt, int *tj_pf, bool *is_bgrx) {
    switch (fmt) {
        case WL_SHM_FORMAT_XRGB8888:
        case WL_SHM_FORMAT_ARGB8888:
            *tj_pf = TJPF_BGRX;
            *is_bgrx = true;
            return true;
        case WL_SHM_FORMAT_XBGR8888:
        case WL_SHM_FORMAT_ABGR8888:
            *tj_pf = TJPF_RGBX;
            *is_bgrx = false;
            return true;
        default:
            return false;
    }
}

/* ---------- Screencopy frame listener ---------- */
static void sc_buffer(void *d, struct zwlr_screencopy_frame_v1 *frame,
                      uint32_t format, uint32_t w, uint32_t h, uint32_t stride) {
    AppState *st = (AppState *)d;
    st->cap_format = format;
    st->cap_w = w;
    st->cap_h = h;
    st->cap_stride = stride;
    if (st->screencopy_ver < 3) {
        if (ensure_shm_buffer(st, w, h, stride, format)) {
            zwlr_screencopy_frame_v1_copy(frame, st->shm_buf);
            st->cap_pending_copy = true;
        } else {
            st->cap_failed = true;
        }
    }
}
static void sc_flags(void *d, struct zwlr_screencopy_frame_v1 *frame, uint32_t flags) {
    (void)frame;
    ((AppState *)d)->cap_flags = flags;
}
static void sc_ready(void *d, struct zwlr_screencopy_frame_v1 *frame,
                     uint32_t tv_sec_hi, uint32_t tv_sec_lo, uint32_t tv_nsec) {
    (void)frame; (void)tv_sec_hi; (void)tv_sec_lo; (void)tv_nsec;
    ((AppState *)d)->cap_done = true;
}
static void sc_failed(void *d, struct zwlr_screencopy_frame_v1 *frame) {
    (void)frame;
    ((AppState *)d)->cap_failed = true;
}
static void sc_damage(void *d, struct zwlr_screencopy_frame_v1 *frame,
                      uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    (void)d; (void)frame; (void)x; (void)y; (void)w; (void)h;
}
static void sc_linux_dmabuf(void *d, struct zwlr_screencopy_frame_v1 *frame,
                            uint32_t format, uint32_t w, uint32_t h) {
    (void)d; (void)frame; (void)format; (void)w; (void)h;
}
static void sc_buffer_done(void *d, struct zwlr_screencopy_frame_v1 *frame) {
    AppState *st = (AppState *)d;
    if (!st->cap_pending_copy && st->cap_w > 0 && st->cap_h > 0) {
        if (ensure_shm_buffer(st, st->cap_w, st->cap_h, st->cap_stride, st->cap_format)) {
            zwlr_screencopy_frame_v1_copy(frame, st->shm_buf);
            st->cap_pending_copy = true;
        } else {
            st->cap_failed = true;
        }
    }
}

static const struct zwlr_screencopy_frame_v1_listener sc_listener = {
    .buffer = sc_buffer,
    .flags = sc_flags,
    .ready = sc_ready,
    .failed = sc_failed,
    .damage = sc_damage,
    .linux_dmabuf = sc_linux_dmabuf,
    .buffer_done = sc_buffer_done,
};

#endif /* SEATBOX_WL_PROTOCOL_H */
