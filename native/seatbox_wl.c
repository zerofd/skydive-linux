#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/input-event-codes.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <turbojpeg.h>
#include <wayland-client.h>
#include <xkbcommon/xkbcommon.h>

#include "gen/virtual-keyboard-unstable-v1-client-protocol.h"
#include "gen/wlr-screencopy-unstable-v1-client-protocol.h"
#include "gen/wlr-virtual-pointer-unstable-v1-client-protocol.h"
#include "gen/xdg-output-unstable-v1-client-protocol.h"

static volatile sig_atomic_t g_stop_requested = 0;
static char g_raw_shm_name[64] = {0};

static void on_term_signal(int sig) {
    (void)sig;
    g_stop_requested = 1;
}

static void cleanup_raw_shm_atexit(void) {
    if (g_raw_shm_name[0] != '\0') {
        shm_unlink(g_raw_shm_name);
        g_raw_shm_name[0] = '\0';
    }
}

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint64_t epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

typedef struct {
    unsigned char *jpeg;
    unsigned long jpeg_size;
    uint8_t *pixels;
    size_t pixels_cap;
    uint64_t fhash;
    uint32_t w;
    uint32_t h;
    int rx;
    int ry;
    int format;
    int quality;
    bool is_region;
} JpegCache;

#define MAX_OUTPUTS 16
#define MAX_HELD_BTNS 16
#define MAX_HELD_KEYS 32

typedef struct AppState AppState;

typedef struct {
    AppState *app;
    struct wl_output *wl;
    struct zxdg_output_v1 *xdg;
    uint32_t reg_id;
    uint32_t w;
    uint32_t h;
    int32_t x;
    int32_t y;
    int32_t logical_x;
    int32_t logical_y;
    uint32_t logical_w;
    uint32_t logical_h;
    bool has_logical_size;
    int32_t scale;
    int32_t transform;
    char name[64];
    bool in_use;
} OutputEntry;

struct AppState {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_shm *shm;
    struct wl_seat *seat;
    struct wl_output *output;
    struct zxdg_output_manager_v1 *xdg_out_mgr;
    OutputEntry outputs[MAX_OUTPUTS];
    int active_output;
    struct zwlr_screencopy_manager_v1 *screencopy_mgr;
    uint32_t screencopy_ver;
    struct zwlr_virtual_pointer_manager_v1 *vptr_mgr;
    uint32_t vptr_ver;
    struct zwlr_virtual_pointer_v1 *vptr;
    struct zwp_virtual_keyboard_manager_v1 *vkbd_mgr;
    struct zwp_virtual_keyboard_v1 *vkbd;

    uint32_t out_w;
    uint32_t out_h;
    int32_t out_x;
    int32_t out_y;
    uint32_t logical_w;
    uint32_t logical_h;
    int32_t logical_x;
    int32_t logical_y;
    int32_t out_scale;
    int32_t out_transform;
    char out_name[64];
    uint64_t geom_seq;

    /* Watchdog: track held buttons, keys, and modifiers so EOF/signal never leaves stuck input */
    uint32_t held_btns[MAX_HELD_BTNS];
    int n_held_btns;
    uint32_t held_keys[MAX_HELD_KEYS];
    int n_held_keys;
    uint32_t held_mods_dep;
    uint32_t held_mods_lat;
    uint32_t held_mods_loc;
    uint32_t held_mods_grp;

    /* Reused SHM capture buffer */
    int shm_fd;
    void *shm_data;
    size_t shm_size;
    struct wl_shm_pool *shm_pool;
    struct wl_buffer *shm_buf;
    uint32_t buf_w;
    uint32_t buf_h;
    uint32_t buf_stride;
    uint32_t buf_format;

    /* Reused POSIX SHM buffer for CAP_RAW packed RGB24 */
    int raw_shm_fd;
    void *raw_shm_data;
    size_t raw_shm_cap;
    char raw_shm_name[64];

    /* Per-capture state */
    bool cap_pending_copy;
    bool cap_done;
    bool cap_failed;
    uint32_t cap_flags;
    uint32_t cap_w;
    uint32_t cap_h;
    uint32_t cap_stride;
    uint32_t cap_format;

    /* Reused work buffer + upright transform buffer + persistent CAP_DIFF ref + JPEG reuse cache */
    uint8_t *work_buf;
    size_t work_buf_cap;
    uint8_t *rot_buf;
    size_t rot_buf_cap;
    uint8_t *prev_diff_pixels;
    size_t prev_diff_cap;
    uint32_t prev_diff_w;
    uint32_t prev_diff_h;
    uint64_t prev_diff_geom_seq;
    uint64_t prev_diff_hash;
    bool prev_diff_valid;
    JpegCache cache;
    tjhandle tj;
};

static void invalidate_jpeg_cache(AppState *st) {
    if (st->cache.jpeg) {
        tjFree(st->cache.jpeg);
        st->cache.jpeg = NULL;
        st->cache.jpeg_size = 0;
    }
    st->cache.w = 0;
    st->cache.h = 0;
    st->prev_diff_valid = false;
}

static bool transform_swaps_axes(int32_t tr) {
    return tr == WL_OUTPUT_TRANSFORM_90 || tr == WL_OUTPUT_TRANSFORM_270 ||
           tr == WL_OUTPUT_TRANSFORM_FLIPPED_90 || tr == WL_OUTPUT_TRANSFORM_FLIPPED_270;
}

static void compute_logical_dims(const OutputEntry *e, uint32_t *lw_out, uint32_t *lh_out) {
    if (e->has_logical_size && e->logical_w > 0 && e->logical_h > 0) {
        *lw_out = e->logical_w;
        *lh_out = e->logical_h;
        return;
    }
    int32_t sc = e->scale > 0 ? e->scale : 1;
    uint32_t w = e->w > 0 ? (e->w + (uint32_t)sc - 1) / (uint32_t)sc : 0;
    uint32_t h = e->h > 0 ? (e->h + (uint32_t)sc - 1) / (uint32_t)sc : 0;
    if (transform_swaps_axes(e->transform)) {
        *lw_out = h;
        *lh_out = w;
    } else {
        *lw_out = w;
        *lh_out = h;
    }
}

#include "seatbox_wl_protocol.h"
#include "seatbox_wl_input.h"
#include "seatbox_wl_capture.h"

static void cleanup_state(AppState *st) {
    /* Watchdog: unconditionally release all held buttons, keys, and modifiers before teardown.
     * Sync before destroying vptr/vkbd so the compositor forwards releases prior to disconnect. */
    (void)release_all_inputs(st, NULL, NULL, true);

    if (st->tj) tjDestroy(st->tj);
    free(st->work_buf);
    free(st->rot_buf);
    free(st->prev_diff_pixels);
    free(st->cache.pixels);
    if (st->cache.jpeg) tjFree(st->cache.jpeg);
    free_raw_shm(st);
    free_shm_buffer(st);
    if (st->vkbd) zwp_virtual_keyboard_v1_destroy(st->vkbd);
    if (st->vkbd_mgr) zwp_virtual_keyboard_manager_v1_destroy(st->vkbd_mgr);
    if (st->vptr) zwlr_virtual_pointer_v1_destroy(st->vptr);
    if (st->vptr_mgr) zwlr_virtual_pointer_manager_v1_destroy(st->vptr_mgr);
    if (st->screencopy_mgr) zwlr_screencopy_manager_v1_destroy(st->screencopy_mgr);
    for (int i = 0; i < MAX_OUTPUTS; i++) {
        if (st->outputs[i].in_use) {
            if (st->outputs[i].xdg) {
                zxdg_output_v1_destroy(st->outputs[i].xdg);
                st->outputs[i].xdg = NULL;
            }
            if (st->outputs[i].wl) {
                wl_output_destroy(st->outputs[i].wl);
                st->outputs[i].wl = NULL;
            }
            st->outputs[i].in_use = false;
        }
    }
    if (st->xdg_out_mgr) zxdg_output_manager_v1_destroy(st->xdg_out_mgr);
    st->output = NULL;
    st->active_output = -1;
    if (st->seat) wl_seat_destroy(st->seat);
    if (st->shm) wl_shm_destroy(st->shm);
    if (st->registry) wl_registry_destroy(st->registry);
    if (st->display) wl_display_disconnect(st->display);
}

int main(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_term_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    atexit(cleanup_raw_shm_atexit);

    AppState st;
    memset(&st, 0, sizeof(st));
    st.shm_fd = -1;
    st.raw_shm_fd = -1;
    st.active_output = -1;
    st.out_scale = 1;
    st.geom_seq = 1;

    st.display = wl_display_connect(NULL);
    if (!st.display) {
        fprintf(stderr, "seatbox_wl: failed to connect to Wayland display\n");
        return 1;
    }
    st.registry = wl_display_get_registry(st.display);
    wl_registry_add_listener(st.registry, &reg_listener, &st);
    if (!sync_display(st.display) ||
        !sync_display(st.display) || /* receive wl_output modes & bind xdg_output */
        !sync_display(st.display)) { /* receive xdg_output logical_size/position */
        fprintf(stderr, "seatbox_wl: wayland bootstrap sync timed out\n");
        cleanup_state(&st);
        return 1;
    }

    rebind_virtual_pointer(&st);
    setup_virtual_keyboard(&st);
    if (!sync_display(st.display)) {
        fprintf(stderr, "seatbox_wl: wayland input sync timed out\n");
        cleanup_state(&st);
        return 1;
    }

    st.tj = tjInitCompress();
    if (!st.tj) {
        fprintf(stderr, "seatbox_wl: tjInitCompress failed\n");
        cleanup_state(&st);
        return 1;
    }

    const size_t max_cmd_line = 65536;
    char *line = NULL;
    size_t line_cap = 0;
    ssize_t nread;
    while (!g_stop_requested && (nread = getline(&line, &line_cap, stdin)) >= 0) {
        if ((size_t)nread > max_cmd_line) {
            reply_error("line_too_long");
            if (line_cap > max_cmd_line * 2) {
                free(line);
                line = NULL;
                line_cap = 0;
            }
            continue;
        }
        size_t n = (size_t)nread;
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;

        if (strcmp(line, "PING") == 0) {
            poll_wayland_events(&st);
            uint32_t lw = st.logical_w > 0 ? st.logical_w : st.out_w;
            uint32_t lh = st.logical_h > 0 ? st.logical_h : st.out_h;
            char out_esc[256];
            json_escape_str(st.out_name, out_esc, sizeof(out_esc));
            printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"out_w\":%u,\"out_h\":%u,"
                   "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
                   "\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"outputs\":%d,"
                   "\"geom_seq\":%" PRIu64 ",\"has_screencopy\":%s,\"has_pointer\":%s,\"has_keyboard\":%s}\n",
                   lw, lh, st.out_w, st.out_h,
                   lw, lh, st.logical_x, st.logical_y,
                   st.out_scale, st.out_transform, out_esc, count_outputs(&st), st.geom_seq,
                   st.screencopy_mgr ? "true" : "false",
                   st.vptr ? "true" : "false",
                   st.vkbd ? "true" : "false");
            fflush(stdout);
        } else if (strncmp(line, "OUTPUT ", 7) == 0) {
            poll_wayland_events(&st);
            const char *want = line + 7;
            int found = -1;
            for (int attempt = 0; attempt < 3 && found < 0; attempt++) {
                if (attempt > 0 && !sync_display(st.display)) break;
                for (int i = 0; i < MAX_OUTPUTS; i++) {
                    if (st.outputs[i].in_use && strcmp(st.outputs[i].name, want) == 0) {
                        found = i;
                        break;
                    }
                }
            }
            if (found < 0) {
                reply_error("output_not_found");
            } else {
                if (!st.outputs[found].has_logical_size || st.outputs[found].w == 0) {
                    (void)sync_display(st.display);
                }
                st.active_output = found;
                sync_active_output(&st);
                rebind_virtual_pointer(&st);
                (void)sync_display(st.display);
                uint32_t lw = st.logical_w > 0 ? st.logical_w : st.out_w;
                uint32_t lh = st.logical_h > 0 ? st.logical_h : st.out_h;
                char out_esc[256];
                json_escape_str(st.out_name, out_esc, sizeof(out_esc));
                printf("{\"ok\":true,\"w\":%u,\"h\":%u,\"out_w\":%u,\"out_h\":%u,"
                       "\"logical_w\":%u,\"logical_h\":%u,\"logical_x\":%d,\"logical_y\":%d,"
                       "\"scale\":%d,\"transform\":%d,\"output\":\"%s\",\"outputs\":%d,\"geom_seq\":%" PRIu64 "}\n",
                       lw, lh, st.out_w, st.out_h,
                       lw, lh, st.logical_x, st.logical_y,
                       st.out_scale, st.out_transform, out_esc, count_outputs(&st), st.geom_seq);
                fflush(stdout);
            }
        } else if (strcmp(line, "CAP_RAW") == 0 || strncmp(line, "CAP_RAW ", 8) == 0) {
            poll_wayland_events(&st);
            double scale = 1.0;
            int ov = 0;
            if (line[7] == ' ') {
                int parsed = sscanf(line + 8, "%lf %d", &scale, &ov);
                if (parsed < 1) {
                    reply_error("bad_cap_raw_args");
                    continue;
                }
            }
            handle_capture_raw(&st, scale, ov);
        } else if (strcmp(line, "CAP_DIFF") == 0 || strncmp(line, "CAP_DIFF ", 9) == 0) {
            poll_wayland_events(&st);
            int quality = 80, cx = -1, cy = -1, ov = 0;
            char prev_h[64] = {0};
            if (line[8] == ' ') {
                int parsed = sscanf(line + 9, "%d %d %d %d %63s", &quality, &cx, &cy, &ov, prev_h);
                if (parsed < 1) {
                    reply_error("bad_cap_diff_args");
                    continue;
                }
            }
            handle_capture_diff(&st, quality, cx, cy, ov, prev_h);
        } else if (strncmp(line, "CAP_REGION ", 11) == 0) {
            poll_wayland_events(&st);
            int rx = 0, ry = 0, rw = 640, rh = 360, quality = 85, cx = -1, cy = -1, ov = 0;
            if (sscanf(line + 11, "%d %d %d %d %d %d %d %d", &rx, &ry, &rw, &rh, &quality, &cx, &cy, &ov) < 4) {
                reply_error("bad_cap_region_args");
                continue;
            }
            handle_capture_region(&st, rx, ry, rw, rh, quality, cx, cy, ov);
        } else if (strcmp(line, "CAP") == 0 || strncmp(line, "CAP ", 4) == 0) {
            poll_wayland_events(&st);
            double scale = 0.6667;
            int quality = 75, cx = -1, cy = -1, ov = 1;
            if (line[3] == ' ') {
                int parsed = sscanf(line + 4, "%lf %d %d %d %d", &scale, &quality, &cx, &cy, &ov);
                if (parsed < 1) {
                    reply_error("bad_cap_args");
                    continue;
                }
            }
            handle_capture(&st, scale, quality, cx, cy, ov);
        } else if (strncmp(line, "MOVE ", 5) == 0) {
            poll_wayland_events(&st);
            int x = 0, y = 0;
            uint32_t mw = st.logical_w > 0 ? st.logical_w : st.out_w;
            uint32_t mh = st.logical_h > 0 ? st.logical_h : st.out_h;
            if (st.vptr && sscanf(line + 5, "%d %d", &x, &y) == 2 && mw > 0 && mh > 0) {
                if (x < 0) x = 0;
                if (y < 0) y = 0;
                if ((uint32_t)x >= mw) x = (int)mw - 1;
                if ((uint32_t)y >= mh) y = (int)mh - 1;
                uint32_t px = (uint32_t)x, py = (uint32_t)y, ex = mw, ey = mh;
                if (st.vptr_ver >= 2 && st.output) {
                    logical_to_panel_pointer(st.out_transform, (uint32_t)x, (uint32_t)y,
                                             mw, mh, &px, &py, &ex, &ey);
                }
                zwlr_virtual_pointer_v1_motion_absolute(st.vptr, (uint32_t)now_ms(),
                                                        px, py, ex, ey);
                zwlr_virtual_pointer_v1_frame(st.vptr);
                if (!flush_display(st.display)) {
                    reply_error("wayland_flush_failed");
                } else {
                    printf("{\"ok\":true}\n");
                    fflush(stdout);
                }
            } else {
                reply_error("move_failed");
            }
        } else if (strncmp(line, "REL ", 4) == 0) {
            double dx = 0, dy = 0;
            if (st.vptr && sscanf(line + 4, "%lf %lf", &dx, &dy) == 2 && isfinite(dx) && isfinite(dy)) {
                zwlr_virtual_pointer_v1_motion(st.vptr, (uint32_t)now_ms(),
                                               wl_fixed_from_double(dx), wl_fixed_from_double(dy));
                zwlr_virtual_pointer_v1_frame(st.vptr);
                if (!flush_display(st.display)) {
                    reply_error("wayland_flush_failed");
                } else {
                    printf("{\"ok\":true}\n");
                    fflush(stdout);
                }
            } else {
                reply_error("rel_failed");
            }
        } else if (strncmp(line, "BTN ", 4) == 0) {
            uint32_t code = 0;
            int down = 0;
            char name[32] = {0};
            if (st.vptr && sscanf(line + 4, "%31s %d", name, &down) == 2 &&
                (down == 0 || down == 1) && parse_button_code(name, &code)) {
                if (down && !track_held_code(st.held_btns, &st.n_held_btns, MAX_HELD_BTNS, code, true)) {
                    reply_error("held_btn_limit");
                } else {
                    zwlr_virtual_pointer_v1_button(st.vptr, (uint32_t)now_ms(), code,
                                                   down ? WL_POINTER_BUTTON_STATE_PRESSED
                                                        : WL_POINTER_BUTTON_STATE_RELEASED);
                    zwlr_virtual_pointer_v1_frame(st.vptr);
                    if (!flush_display(st.display)) {
                        if (down) (void)track_held_code(st.held_btns, &st.n_held_btns, MAX_HELD_BTNS, code, false);
                        reply_error("wayland_flush_failed");
                    } else {
                        if (!down) (void)track_held_code(st.held_btns, &st.n_held_btns, MAX_HELD_BTNS, code, false);
                        printf("{\"ok\":true}\n");
                        fflush(stdout);
                    }
                }
            } else {
                reply_error("btn_failed");
            }
        } else if (strncmp(line, "SCROLL ", 7) == 0) {
            double dx = 0, dy = 0;
            if (st.vptr && sscanf(line + 7, "%lf %lf", &dx, &dy) == 2 && isfinite(dx) && isfinite(dy)) {
                uint32_t t = (uint32_t)now_ms();
                zwlr_virtual_pointer_v1_axis_source(st.vptr, WL_POINTER_AXIS_SOURCE_WHEEL);
                if (dy != 0.0) {
                    zwlr_virtual_pointer_v1_axis_discrete(st.vptr, t, WL_POINTER_AXIS_VERTICAL_SCROLL,
                                                          wl_fixed_from_double(dy * 15.0),
                                                          (int32_t)(dy > 0 ? ceil(dy) : floor(dy)));
                }
                if (dx != 0.0) {
                    zwlr_virtual_pointer_v1_axis_discrete(st.vptr, t, WL_POINTER_AXIS_HORIZONTAL_SCROLL,
                                                          wl_fixed_from_double(dx * 15.0),
                                                          (int32_t)(dx > 0 ? ceil(dx) : floor(dx)));
                }
                zwlr_virtual_pointer_v1_frame(st.vptr);
                if (!flush_display(st.display)) {
                    reply_error("wayland_flush_failed");
                } else {
                    printf("{\"ok\":true}\n");
                    fflush(stdout);
                }
            } else {
                reply_error("scroll_failed");
            }
        } else if (strncmp(line, "KEY ", 4) == 0) {
            uint32_t code = 0;
            int down = 0;
            if (st.vkbd && sscanf(line + 4, "%u %d", &code, &down) == 2 && (down == 0 || down == 1)) {
                if (down && !track_held_code(st.held_keys, &st.n_held_keys, MAX_HELD_KEYS, code, true)) {
                    reply_error("held_key_limit");
                } else {
                    zwp_virtual_keyboard_v1_key(st.vkbd, (uint32_t)now_ms(), code,
                                                down ? WL_KEYBOARD_KEY_STATE_PRESSED
                                                     : WL_KEYBOARD_KEY_STATE_RELEASED);
                    if (!flush_display(st.display)) {
                        if (down) (void)track_held_code(st.held_keys, &st.n_held_keys, MAX_HELD_KEYS, code, false);
                        reply_error("wayland_flush_failed");
                    } else {
                        if (!down) (void)track_held_code(st.held_keys, &st.n_held_keys, MAX_HELD_KEYS, code, false);
                        printf("{\"ok\":true}\n");
                        fflush(stdout);
                    }
                }
            } else {
                reply_error("key_failed");
            }
        } else if (strncmp(line, "MODS ", 5) == 0) {
            uint32_t dep = 0, lat = 0, loc = 0, grp = 0;
            if (st.vkbd && sscanf(line + 5, "%u %u %u %u", &dep, &lat, &loc, &grp) >= 1) {
                zwp_virtual_keyboard_v1_modifiers(st.vkbd, dep, lat, loc, grp);
                if (!flush_display(st.display)) {
                    reply_error("wayland_flush_failed");
                } else {
                    st.held_mods_dep = dep;
                    st.held_mods_lat = lat;
                    st.held_mods_loc = loc;
                    st.held_mods_grp = grp;
                    printf("{\"ok\":true}\n");
                    fflush(stdout);
                }
            } else {
                reply_error("mods_failed");
            }
        } else if (strcmp(line, "RELEASE_ALL") == 0) {
            int nb = 0, nk = 0;
            bool had_mods = (st.held_mods_dep || st.held_mods_lat || st.held_mods_loc || st.held_mods_grp);
            bool ok = release_all_inputs(&st, &nb, &nk, true);
            printf("{\"ok\":%s,\"buttons_released\":%d,\"keys_released\":%d,\"mods_cleared\":%s}\n",
                   ok ? "true" : "false", nb, nk, had_mods ? "true" : "false");
            fflush(stdout);
        } else if (strcmp(line, "QUIT") == 0) {
            printf("{\"ok\":true}\n");
            fflush(stdout);
            break;
        } else {
            reply_error("unknown_cmd");
        }
    }

    free(line);
    cleanup_state(&st);
    return 0;
}
