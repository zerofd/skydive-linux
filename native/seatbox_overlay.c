#define _GNU_SOURCE
/*
 * seatbox_overlay.c — Native C99 zwlr_layer_shell_v1 self-masking click-through desktop HUD.
 *
 * Draws OpenAI-Seatbox-style live desktop visuals directly over Hyprland/Sway without stealing
 * pointer focus or clicks (empty wl_region input mask):
 *   - Distinct cyan-outlined dark Seatbox agent cursor + smooth fading trail
 *   - Live neon target highlight boxes (cyan / green / amber / pulsing red for Review Pause)
 *   - Translucent Glass Annotation cards on the desktop
 *   - Top-center floating status pill ("Working" / "Review Pause" / "Paused" / "Done" / "Error")
 *   - Instant <1 ms self-masking via HIDE / SHOW (detaches buffer + wl_display_roundtrip)
 *     so seatbox_wl screenshots NEVER see the overlay ("Let the model see Seatbox" = false).
 *
 * Stdin protocol (one command per line):
 *   CURSOR <x> <y>
 *   BOX <x1> <y1> <x2> <y2> <cyan|red|green|amber> [label...]
 *   CLEAR_BOXES
 *   CARD <x> <y> <w> <h> <text...>
 *   CLEAR_CARDS
 *   STATUS <working|review|paused|done|error> [text...]
 *   ARROW / PATH / RING commands also supported
 *   HIDE          -> replies "OK HIDE\n" after bounded compositor sync
 *   SHOW          -> replies "OK SHOW\n" after bounded compositor sync
 *   CLEAR
 *   QUIT
 */

#include <cairo/cairo.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>

#include "gen/xdg-shell-client-protocol.h"
#include "gen/wlr-layer-shell-unstable-v1-client-protocol.h"

#define MAX_TRAIL 28
#define MAX_BOXES 16
#define MAX_CARDS 6
#define MAX_ARROWS 12
#define MAX_PATHS 16
#define MAX_PATH_PTS 64
#define MAX_RINGS 12
#define MAX_CMD_LINE 65536

typedef struct {
    double x, y;
} Point2D;

typedef struct {
    Point2D pts[MAX_PATH_PTS];
    int n_pts;
    double width;
    char color[16];
} OverlayPath;

typedef struct {
    double x, y, radius;
    char color[16];
    char label[64];
} OverlayRing;

typedef struct {
    double x1, y1, x2, y2;
    char color[16];
    char label[96];
} OverlayBox;

typedef struct {
    double x, y, w, h;
    char text[160];
} OverlayCard;

typedef struct {
    double x1, y1, x2, y2;
    char color[16];
    char label[96];
} OverlayArrow;

typedef struct {
    struct wl_buffer *buf;
    void *data;
    size_t size;
    int w, h, stride;
    bool busy;
} ShmBuf;

typedef struct {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_compositor *compositor;
    struct wl_shm *shm;
    struct zwlr_layer_shell_v1 *layer_shell;
    struct wl_surface *surface;
    struct zwlr_layer_surface_v1 *layer_surface;

    int width, height;
    bool configured;
    bool hidden;
    ShmBuf bufs[2];
    int cur_buf;

    bool has_cursor;
    double cursor_x, cursor_y;
    Point2D trail[MAX_TRAIL];
    int trail_len;

    OverlayBox boxes[MAX_BOXES];
    int n_boxes;

    OverlayCard cards[MAX_CARDS];
    int n_cards;

    OverlayArrow arrows[MAX_ARROWS];
    int n_arrows;

    OverlayPath paths[MAX_PATHS];
    int n_paths;

    OverlayRing rings[MAX_RINGS];
    int n_rings;

    char status_state[16];
    char status_text[128];
} App;

static volatile sig_atomic_t g_quit = 0;

static void handle_signal(int sig) {
    (void)sig;
    g_quit = 1;
}

static void buf_release(void *data, struct wl_buffer *wl_buffer) {
    (void)wl_buffer;
    ShmBuf *b = (ShmBuf *)data;
    b->busy = false;
}

static const struct wl_buffer_listener buf_listener = {
    .release = buf_release,
};

static void destroy_shm_buf(ShmBuf *b) {
    if (b->buf) {
        wl_buffer_destroy(b->buf);
        b->buf = NULL;
    }
    if (b->data && b->data != MAP_FAILED) {
        munmap(b->data, b->size);
        b->data = NULL;
    }
    b->size = 0;
    b->w = b->h = b->stride = 0;
    b->busy = false;
}

static void on_sync_done(void *data, struct wl_callback *cb, uint32_t serial) {
    (void)serial;
    bool *done = (bool *)data;
    *done = true;
    wl_callback_destroy(cb);
}

static const struct wl_callback_listener sync_listener = {
    .done = on_sync_done,
};

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static bool flush_or_warn(struct wl_display *dpy, const char *ctx) {
    if (!dpy) return false;
    const uint64_t deadline = now_ms() + 1000ULL;
    while (wl_display_flush(dpy) < 0) {
        int err = errno;
        if (err != EAGAIN) {
            fprintf(stderr, "seatbox_overlay: wl_display_flush failed (%s): %s\n",
                    ctx ? ctx : "unknown", strerror(err));
            return false;
        }
        uint64_t now = now_ms();
        if (now >= deadline) {
            fprintf(stderr, "seatbox_overlay: wl_display_flush timed out (%s)\n",
                    ctx ? ctx : "unknown");
            return false;
        }
        struct pollfd pfd = { .fd = wl_display_get_fd(dpy), .events = POLLOUT };
        int rc = poll(&pfd, 1, (int)(deadline - now));
        if (rc < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "seatbox_overlay: wl_display_flush poll failed (%s): %s\n",
                    ctx ? ctx : "unknown", strerror(errno));
            return false;
        }
        if (rc == 0 || !(pfd.revents & POLLOUT)) {
            fprintf(stderr, "seatbox_overlay: wl_display_flush poll timeout (%s)\n",
                    ctx ? ctx : "unknown");
            return false;
        }
    }
    return true;
}

static bool bounded_roundtrip(struct wl_display *dpy, int timeout_ms) {
    if (!dpy || timeout_ms <= 0) return false;
    bool done = false;
    struct wl_callback *cb = wl_display_sync(dpy);
    if (!cb) return false;
    if (wl_callback_add_listener(cb, &sync_listener, &done) != 0) {
        wl_callback_destroy(cb);
        return false;
    }
    const uint64_t deadline = now_ms() + (uint64_t)timeout_ms;
    int fd = wl_display_get_fd(dpy);
    while (!done) {
        if (wl_display_dispatch_pending(dpy) < 0) break;
        if (done) break;
        uint64_t now = now_ms();
        if (now >= deadline) break;
        if (wl_display_prepare_read(dpy) != 0) {
            if (errno != EAGAIN) break;
            continue;
        }
        struct pollfd pfd = { .fd = fd, .events = POLLIN };
        if (wl_display_flush(dpy) < 0) {
            if (errno != EAGAIN) {
                wl_display_cancel_read(dpy);
                break;
            }
            pfd.events |= POLLOUT;
        }
        uint64_t rem = deadline - now;
        int step = rem > 50 ? 50 : (int)rem;
        int rc = poll(&pfd, 1, step);
        if (rc > 0 && (pfd.revents & POLLIN)) {
            if (wl_display_read_events(dpy) < 0) break;
        } else {
            wl_display_cancel_read(dpy);
            if (rc < 0 && errno != EINTR) break;
            if (rc > 0 && (pfd.revents & (POLLHUP | POLLERR))) break;
        }
    }
    if (!done) {
        wl_callback_destroy(cb);
        return false;
    }
    return true;
}

static bool create_shm_buf(App *app, ShmBuf *b, int w, int h) {
    destroy_shm_buf(b);
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384) return false;
    if ((size_t)w > (size_t)INT32_MAX / 4u) return false;
    int stride = w * 4;
    if ((size_t)h > (size_t)INT32_MAX / (size_t)stride) return false;
    size_t size = (size_t)stride * (size_t)h;
    int fd = memfd_create("seatbox-overlay", MFD_CLOEXEC);
    if (fd < 0) return false;
    if (ftruncate(fd, (off_t)size) < 0) {
        close(fd);
        return false;
    }
    void *data = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) {
        close(fd);
        return false;
    }
    struct wl_shm_pool *pool = wl_shm_create_pool(app->shm, fd, (int32_t)size);
    close(fd);
    if (!pool) {
        munmap(data, size);
        return false;
    }
    b->buf = wl_shm_pool_create_buffer(pool, 0, w, h, stride, WL_SHM_FORMAT_ARGB8888);
    wl_shm_pool_destroy(pool);
    if (!b->buf) {
        munmap(data, size);
        return false;
    }
    wl_buffer_add_listener(b->buf, &buf_listener, b);
    b->data = data;
    b->size = size;
    b->w = w;
    b->h = h;
    b->stride = stride;
    b->busy = false;
    return true;
}

static void rounded_rect(cairo_t *cr, double x, double y, double w, double h, double r) {
    if (r > w * 0.5) r = w * 0.5;
    if (r > h * 0.5) r = h * 0.5;
    cairo_new_sub_path(cr);
    cairo_arc(cr, x + w - r, y + r, r, -M_PI / 2.0, 0.0);
    cairo_arc(cr, x + w - r, y + h - r, r, 0.0, M_PI / 2.0);
    cairo_arc(cr, x + r, y + h - r, r, M_PI / 2.0, M_PI);
    cairo_arc(cr, x + r, y + r, r, M_PI, 3.0 * M_PI / 2.0);
    cairo_close_path(cr);
}

static void pick_color(const char *name, double *r, double *g, double *b) {
    if (strcmp(name, "red") == 0) {
        *r = 1.0; *g = 0.24; *b = 0.34;
    } else if (strcmp(name, "green") == 0) {
        *r = 0.22; *g = 0.94; *b = 0.58;
    } else if (strcmp(name, "amber") == 0) {
        *r = 1.0; *g = 0.74; *b = 0.18;
    } else if (strcmp(name, "white") == 0) {
        *r = 0.96; *g = 0.98; *b = 1.0;
    } else {
        *r = 0.18; *g = 0.88; *b = 1.0;
    }
}

static void render_frame(App *app) {
    if (!app->configured || app->width <= 0 || app->height <= 0) return;

    if (app->hidden) {
        int idx = app->cur_buf;
        if (app->bufs[idx].busy) idx = 1 - idx;
        ShmBuf *b = &app->bufs[idx];
        if (!b->buf || b->w != app->width || b->h != app->height) {
            if (!create_shm_buf(app, b, app->width, app->height)) return;
        }
        memset(b->data, 0, b->size);
        b->busy = true;
        wl_surface_attach(app->surface, b->buf, 0, 0);
        wl_surface_damage_buffer(app->surface, 0, 0, b->w, b->h);
        wl_surface_commit(app->surface);
        app->cur_buf = 1 - idx;
        return;
    }

    int idx = app->cur_buf;
    if (app->bufs[idx].busy) idx = 1 - idx;
    ShmBuf *b = &app->bufs[idx];
    if (!b->buf || b->w != app->width || b->h != app->height) {
        if (!create_shm_buf(app, b, app->width, app->height)) return;
    }

    memset(b->data, 0, b->size);
    cairo_surface_t *cs = cairo_image_surface_create_for_data(
        (unsigned char *)b->data, CAIRO_FORMAT_ARGB32, b->w, b->h, b->stride);
    cairo_t *cr = cairo_create(cs);

    /* 1. Highlight boxes (target bounding boxes / Review Pause red boxes) */
    for (int i = 0; i < app->n_boxes; i++) {
        OverlayBox *bx = &app->boxes[i];
        double r, g, bl;
        pick_color(bx->color, &r, &g, &bl);
        double bw = bx->x2 - bx->x1;
        double bh = bx->y2 - bx->y1;
        if (bw < 2.0) bw = 2.0;
        if (bh < 2.0) bh = 2.0;

        /* Soft translucent fill */
        rounded_rect(cr, bx->x1, bx->y1, bw, bh, 6.0);
        cairo_set_source_rgba(cr, r, g, bl, strcmp(bx->color, "red") == 0 ? 0.22 : 0.10);
        cairo_fill(cr);

        /* Crisp neon border */
        rounded_rect(cr, bx->x1, bx->y1, bw, bh, 6.0);
        cairo_set_source_rgba(cr, r, g, bl, 0.95);
        cairo_set_line_width(cr, strcmp(bx->color, "red") == 0 ? 3.2 : 2.2);
        cairo_stroke(cr);

        /* Floating tag pill above box */
        if (bx->label[0] != '\0') {
            cairo_select_font_face(cr, "monospace", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
            cairo_set_font_size(cr, 12.0);
            cairo_text_extents_t ext;
            cairo_text_extents(cr, bx->label, &ext);
            double pw = ext.width + 14.0;
            double ph = 20.0;
            double py = bx->y1 - ph - 4.0;
            if (py < 4.0) py = bx->y2 + 4.0;
            rounded_rect(cr, bx->x1, py, pw, ph, 5.0);
            cairo_set_source_rgba(cr, 0.05, 0.07, 0.10, 0.90);
            cairo_fill(cr);
            rounded_rect(cr, bx->x1, py, pw, ph, 5.0);
            cairo_set_source_rgba(cr, r, g, bl, 0.90);
            cairo_set_line_width(cr, 1.2);
            cairo_stroke(cr);
            cairo_set_source_rgba(cr, r, g, bl, 1.0);
            cairo_move_to(cr, bx->x1 + 7.0, py + 14.0);
            cairo_show_text(cr, bx->label);
        }
    }

    /* 2. Glass Annotation cards */
    for (int i = 0; i < app->n_cards; i++) {
        OverlayCard *c = &app->cards[i];
        cairo_select_font_face(cr, "sans-serif", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_NORMAL);
        cairo_set_font_size(cr, 14.0);
        cairo_text_extents_t cext;
        cairo_text_extents(cr, c->text, &cext);
        double cw = c->w;
        if (cext.width + 28.0 > cw) cw = cext.width + 28.0;
        if (c->x + cw > (double)app->width - 12.0) cw = (double)app->width - 12.0 - c->x;
        rounded_rect(cr, c->x, c->y, cw, c->h, 12.0);
        cairo_set_source_rgba(cr, 0.07, 0.09, 0.13, 0.88);
        cairo_fill(cr);
        rounded_rect(cr, c->x, c->y, cw, c->h, 12.0);
        cairo_set_source_rgba(cr, 0.22, 0.88, 1.0, 0.55);
        cairo_set_line_width(cr, 1.5);
        cairo_stroke(cr);

        cairo_set_source_rgba(cr, 0.94, 0.96, 1.0, 0.96);
        cairo_move_to(cr, c->x + 14.0, c->y + 26.0);
        cairo_show_text(cr, c->text);
    }

    /* 2b. Directional callout arrows (OpenAI-Seatbox Guide style) */
    for (int i = 0; i < app->n_arrows; i++) {
        OverlayArrow *ar = &app->arrows[i];
        double r, g, bl;
        pick_color(ar->color, &r, &g, &bl);
        double dx = ar->x2 - ar->x1;
        double dy = ar->y2 - ar->y1;
        double dist = hypot(dx, dy);
        if (dist < 4.0) continue;
        double ang = atan2(dy, dx);
        double head = dist < 24.0 ? dist * 0.45 : 14.0;
        double sx = ar->x2 - head * 0.75 * cos(ang);
        double sy = ar->y2 - head * 0.75 * sin(ang);

        /* Soft outer glow */
        cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
        cairo_set_source_rgba(cr, r, g, bl, 0.28);
        cairo_set_line_width(cr, 7.0);
        cairo_move_to(cr, ar->x1, ar->y1);
        cairo_line_to(cr, sx, sy);
        cairo_stroke(cr);

        /* Crisp shaft */
        cairo_set_source_rgba(cr, r, g, bl, 0.96);
        cairo_set_line_width(cr, 3.0);
        cairo_move_to(cr, ar->x1, ar->y1);
        cairo_line_to(cr, sx, sy);
        cairo_stroke(cr);

        /* Filled arrowhead */
        double a1 = ang + 2.65;
        double a2 = ang - 2.65;
        cairo_new_path(cr);
        cairo_move_to(cr, ar->x2, ar->y2);
        cairo_line_to(cr, ar->x2 + head * cos(a1), ar->y2 + head * sin(a1));
        cairo_line_to(cr, ar->x2 + head * cos(a2), ar->y2 + head * sin(a2));
        cairo_close_path(cr);
        cairo_set_source_rgba(cr, r, g, bl, 0.98);
        cairo_fill(cr);

        if (ar->label[0] != '\0') {
            cairo_select_font_face(cr, "monospace", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
            cairo_set_font_size(cr, 12.0);
            cairo_text_extents_t ext;
            cairo_text_extents(cr, ar->label, &ext);
            double mx = 0.5 * (ar->x1 + ar->x2) - ext.width * 0.5;
            double my = 0.5 * (ar->y1 + ar->y2) - 10.0;
            rounded_rect(cr, mx - 6.0, my - 14.0, ext.width + 12.0, 20.0, 5.0);
            cairo_set_source_rgba(cr, 0.05, 0.07, 0.11, 0.90);
            cairo_fill(cr);
            cairo_set_source_rgba(cr, r, g, bl, 1.0);
            cairo_move_to(cr, mx, my);
            cairo_show_text(cr, ar->label);
        }
    }

    /* 2c. Freehand annotation polylines (PATH) */
    for (int i = 0; i < app->n_paths; i++) {
        OverlayPath *p = &app->paths[i];
        if (p->n_pts < 2) continue;
        double r, g, bl;
        pick_color(p->color, &r, &g, &bl);
        double w = p->width > 0.5 ? p->width : 3.0;
        if (w > 18.0) w = 18.0;
        cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
        cairo_set_line_join(cr, CAIRO_LINE_JOIN_ROUND);
        cairo_new_path(cr);
        cairo_move_to(cr, p->pts[0].x, p->pts[0].y);
        for (int j = 1; j < p->n_pts; j++) {
            cairo_line_to(cr, p->pts[j].x, p->pts[j].y);
        }
        cairo_set_source_rgba(cr, r, g, bl, 0.24);
        cairo_set_line_width(cr, w + 4.0);
        cairo_stroke_preserve(cr);
        cairo_set_source_rgba(cr, r, g, bl, 0.94);
        cairo_set_line_width(cr, w);
        cairo_stroke(cr);
    }

    /* 2d. Target focus rings (RING) */
    for (int i = 0; i < app->n_rings; i++) {
        OverlayRing *rg = &app->rings[i];
        double r, g, bl;
        pick_color(rg->color, &r, &g, &bl);
        double rad = rg->radius > 4.0 ? rg->radius : 18.0;
        cairo_new_path(cr);
        cairo_arc(cr, rg->x, rg->y, rad + 4.0, 0.0, 2.0 * M_PI);
        cairo_set_source_rgba(cr, r, g, bl, 0.22);
        cairo_set_line_width(cr, 6.0);
        cairo_stroke(cr);

        cairo_new_path(cr);
        cairo_arc(cr, rg->x, rg->y, rad, 0.0, 2.0 * M_PI);
        cairo_set_source_rgba(cr, r, g, bl, 0.96);
        cairo_set_line_width(cr, 2.6);
        cairo_stroke(cr);

        if (rg->label[0] != '\0') {
            cairo_select_font_face(cr, "monospace", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
            cairo_set_font_size(cr, 12.0);
            cairo_text_extents_t ext;
            cairo_text_extents(cr, rg->label, &ext);
            double lx = rg->x - ext.width * 0.5;
            double ly = rg->y - rad - 10.0;
            if (ly < 22.0) ly = rg->y + rad + 20.0;
            rounded_rect(cr, lx - 6.0, ly - 14.0, ext.width + 12.0, 20.0, 5.0);
            cairo_set_source_rgba(cr, 0.05, 0.07, 0.11, 0.90);
            cairo_fill(cr);
            cairo_set_source_rgba(cr, r, g, bl, 1.0);
            cairo_move_to(cr, lx, ly);
            cairo_show_text(cr, rg->label);
        }
    }

    /* 3. Top-center floating Seatbox capsule */
    if (app->status_text[0] != '\0') {
        double r, g, bl;
        if (strcmp(app->status_state, "review") == 0 || strcmp(app->status_state, "error") == 0) {
            pick_color("red", &r, &g, &bl);
        } else if (strcmp(app->status_state, "paused") == 0) {
            pick_color("amber", &r, &g, &bl);
        } else if (strcmp(app->status_state, "done") == 0) {
            pick_color("green", &r, &g, &bl);
        } else {
            pick_color("cyan", &r, &g, &bl);
        }

        cairo_select_font_face(cr, "sans-serif", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
        cairo_set_font_size(cr, 13.5);
        cairo_text_extents_t ext;
        cairo_text_extents(cr, app->status_text, &ext);
        double pill_w = ext.width + 64.0;
        if (pill_w < 190.0) pill_w = 190.0;
        if (pill_w > (double)app->width - 80.0) pill_w = (double)app->width - 80.0;
        double pill_h = 38.0;
        double pill_x = ((double)app->width - pill_w) * 0.5;
        double pill_y = 14.0;

        /* Outer glow + glass pill */
        rounded_rect(cr, pill_x, pill_y, pill_w, pill_h, 19.0);
        cairo_set_source_rgba(cr, 0.05, 0.07, 0.11, 0.90);
        cairo_fill(cr);
        rounded_rect(cr, pill_x, pill_y, pill_w, pill_h, 19.0);
        cairo_set_source_rgba(cr, r, g, bl, 0.85);
        cairo_set_line_width(cr, 1.8);
        cairo_stroke(cr);

        /* Pulsing Seatbox orb on left */
        cairo_arc(cr, pill_x + 22.0, pill_y + pill_h * 0.5, 9.0, 0.0, 2.0 * M_PI);
        cairo_set_source_rgba(cr, r, g, bl, 0.28);
        cairo_fill(cr);
        cairo_arc(cr, pill_x + 22.0, pill_y + pill_h * 0.5, 5.2, 0.0, 2.0 * M_PI);
        cairo_set_source_rgba(cr, r, g, bl, 1.0);
        cairo_fill(cr);

        cairo_set_source_rgba(cr, 0.95, 0.97, 1.0, 0.98);
        cairo_move_to(cr, pill_x + 40.0, pill_y + 24.0);
        cairo_show_text(cr, app->status_text);
    }

    /* 4. Agent cursor trail + distinct Seatbox rounded-triangle cursor */
    if (app->trail_len > 1) {
        cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
        for (int i = 1; i < app->trail_len; i++) {
            double t = (double)i / (double)app->trail_len;
            cairo_set_source_rgba(cr, 0.18, 0.88, 1.0, t * 0.65);
            cairo_set_line_width(cr, 1.5 + 5.5 * t);
            cairo_move_to(cr, app->trail[i - 1].x, app->trail[i - 1].y);
            cairo_line_to(cr, app->trail[i].x, app->trail[i].y);
            cairo_stroke(cr);
        }
    }

    if (app->has_cursor) {
        double cx = app->cursor_x;
        double cy = app->cursor_y;
        /* Soft cyan halo */
        cairo_arc(cr, cx, cy, 14.0, 0.0, 2.0 * M_PI);
        cairo_set_source_rgba(cr, 0.18, 0.88, 1.0, 0.22);
        cairo_fill(cr);

        /* Sleek dark rounded-triangle agent cursor with bright cyan/white rim */
        cairo_new_path(cr);
        cairo_move_to(cr, cx, cy);
        cairo_line_to(cr, cx + 22.0, cy + 12.0);
        cairo_line_to(cr, cx + 11.0, cy + 14.0);
        cairo_line_to(cr, cx + 7.0, cy + 25.0);
        cairo_close_path(cr);
        cairo_set_source_rgba(cr, 0.05, 0.08, 0.12, 0.96);
        cairo_fill_preserve(cr);
        cairo_set_source_rgba(cr, 0.26, 0.92, 1.0, 1.0);
        cairo_set_line_width(cr, 2.2);
        cairo_set_line_join(cr, CAIRO_LINE_JOIN_ROUND);
        cairo_stroke(cr);
    }

    cairo_destroy(cr);
    cairo_surface_destroy(cs);

    b->busy = true;
    wl_surface_attach(app->surface, b->buf, 0, 0);
    wl_surface_damage_buffer(app->surface, 0, 0, b->w, b->h);
    wl_surface_commit(app->surface);
    app->cur_buf = 1 - idx;
}

static void layer_configure(void *data, struct zwlr_layer_surface_v1 *ls,
                            uint32_t serial, uint32_t w, uint32_t h) {
    App *app = (App *)data;
    zwlr_layer_surface_v1_ack_configure(ls, serial);
    if (w > 0 && h > 0) {
        app->width = (int)w;
        app->height = (int)h;
    }
    app->configured = true;
    render_frame(app);
}

static void layer_closed(void *data, struct zwlr_layer_surface_v1 *ls) {
    (void)data;
    (void)ls;
    g_quit = 1;
}

static const struct zwlr_layer_surface_v1_listener layer_listener = {
    .configure = layer_configure,
    .closed = layer_closed,
};

static void registry_global(void *data, struct wl_registry *reg, uint32_t name,
                            const char *iface, uint32_t ver) {
    App *app = (App *)data;
    if (strcmp(iface, wl_compositor_interface.name) == 0) {
        app->compositor = wl_registry_bind(reg, name, &wl_compositor_interface, ver < 4 ? ver : 4);
    } else if (strcmp(iface, wl_shm_interface.name) == 0) {
        app->shm = wl_registry_bind(reg, name, &wl_shm_interface, 1);
    } else if (strcmp(iface, zwlr_layer_shell_v1_interface.name) == 0) {
        app->layer_shell = wl_registry_bind(reg, name, &zwlr_layer_shell_v1_interface, 1);
    }
}

static void registry_remove(void *data, struct wl_registry *reg, uint32_t name) {
    (void)data; (void)reg; (void)name;
}

static const struct wl_registry_listener reg_listener = {
    .global = registry_global,
    .global_remove = registry_remove,
};

static void handle_command(App *app, char *line) {
    size_t len = strlen(line);
    while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
        line[--len] = '\0';
    }
    if (len == 0) return;

    if (strcmp(line, "QUIT") == 0) {
        g_quit = 1;
        return;
    }
    if (strcmp(line, "HIDE") == 0) {
        app->hidden = true;
        render_frame(app);
        if (bounded_roundtrip(app->display, 1000)) {
            printf("OK HIDE\n");
        } else {
            printf("ERR TIMEOUT\n");
        }
        fflush(stdout);
        return;
    }
    if (strcmp(line, "SHOW") == 0) {
        app->hidden = false;
        render_frame(app);
        if (bounded_roundtrip(app->display, 1000)) {
            printf("OK SHOW\n");
        } else {
            printf("ERR TIMEOUT\n");
        }
        fflush(stdout);
        return;
    }
    if (strcmp(line, "CLEAR") == 0) {
        app->n_boxes = 0;
        app->n_cards = 0;
        app->n_arrows = 0;
        app->n_paths = 0;
        app->n_rings = 0;
        app->trail_len = 0;
        app->has_cursor = false;
        app->status_text[0] = '\0';
        render_frame(app);
        if (!flush_or_warn(app->display, "CLEAR")) g_quit = 1;
        return;
    }
    if (strcmp(line, "CLEAR_PATHS") == 0) {
        app->n_paths = 0;
        render_frame(app);
        if (!flush_or_warn(app->display, "CLEAR_PATHS")) g_quit = 1;
        return;
    }
    if (strcmp(line, "CLEAR_RINGS") == 0) {
        app->n_rings = 0;
        render_frame(app);
        if (!flush_or_warn(app->display, "CLEAR_RINGS")) g_quit = 1;
        return;
    }
    if (strcmp(line, "CLEAR_BOXES") == 0) {
        app->n_boxes = 0;
        render_frame(app);
        if (!flush_or_warn(app->display, "CLEAR_BOXES")) g_quit = 1;
        return;
    }
    if (strcmp(line, "CLEAR_CARDS") == 0) {
        app->n_cards = 0;
        render_frame(app);
        if (!flush_or_warn(app->display, "CLEAR_CARDS")) g_quit = 1;
        return;
    }
    if (strcmp(line, "CLEAR_ARROWS") == 0) {
        app->n_arrows = 0;
        render_frame(app);
        if (!flush_or_warn(app->display, "CLEAR_ARROWS")) g_quit = 1;
        return;
    }
    if (strncmp(line, "CURSOR ", 7) == 0) {
        double x = 0, y = 0;
        if (sscanf(line + 7, "%lf %lf", &x, &y) == 2) {
            app->has_cursor = true;
            app->cursor_x = x;
            app->cursor_y = y;
            if (app->trail_len == MAX_TRAIL) {
                memmove(&app->trail[0], &app->trail[1], sizeof(Point2D) * (MAX_TRAIL - 1));
                app->trail[MAX_TRAIL - 1] = (Point2D){x, y};
            } else {
                app->trail[app->trail_len++] = (Point2D){x, y};
            }
            render_frame(app);
            if (!flush_or_warn(app->display, "CURSOR")) g_quit = 1;
        }
        return;
    }
    if (strncmp(line, "BOX ", 4) == 0) {
        double x1, y1, x2, y2;
        char col[16] = "cyan";
        int consumed = 0;
        if (sscanf(line + 4, "%lf %lf %lf %lf %15s%n", &x1, &y1, &x2, &y2, col, &consumed) >= 5) {
            if (app->n_boxes == MAX_BOXES) {
                memmove(&app->boxes[0], &app->boxes[1], sizeof(OverlayBox) * (MAX_BOXES - 1));
                app->n_boxes--;
            }
            OverlayBox *bx = &app->boxes[app->n_boxes++];
            bx->x1 = x1; bx->y1 = y1; bx->x2 = x2; bx->y2 = y2;
            snprintf(bx->color, sizeof(bx->color), "%s", col);
            const char *lbl = line + 4 + consumed;
            while (*lbl == ' ') lbl++;
            snprintf(bx->label, sizeof(bx->label), "%s", lbl);
            render_frame(app);
            if (!flush_or_warn(app->display, "BOX")) g_quit = 1;
        }
        return;
    }
    if (strncmp(line, "CARD ", 5) == 0) {
        double x, y, w, h;
        int consumed = 0;
        if (sscanf(line + 5, "%lf %lf %lf %lf%n", &x, &y, &w, &h, &consumed) >= 4) {
            if (app->n_cards == MAX_CARDS) {
                memmove(&app->cards[0], &app->cards[1], sizeof(OverlayCard) * (MAX_CARDS - 1));
                app->n_cards--;
            }
            OverlayCard *c = &app->cards[app->n_cards++];
            c->x = x; c->y = y; c->w = w; c->h = h;
            const char *txt = line + 5 + consumed;
            while (*txt == ' ') txt++;
            snprintf(c->text, sizeof(c->text), "%s", txt);
            render_frame(app);
            if (!flush_or_warn(app->display, "CARD")) g_quit = 1;
        }
        return;
    }
    if (strncmp(line, "ARROW ", 6) == 0) {
        double x1, y1, x2, y2;
        char col[16] = "white";
        int consumed = 0;
        if (sscanf(line + 6, "%lf %lf %lf %lf %15s%n", &x1, &y1, &x2, &y2, col, &consumed) >= 5) {
            if (app->n_arrows == MAX_ARROWS) {
                memmove(&app->arrows[0], &app->arrows[1], sizeof(OverlayArrow) * (MAX_ARROWS - 1));
                app->n_arrows--;
            }
            OverlayArrow *ar = &app->arrows[app->n_arrows++];
            ar->x1 = x1; ar->y1 = y1; ar->x2 = x2; ar->y2 = y2;
            snprintf(ar->color, sizeof(ar->color), "%s", col);
            const char *lbl = line + 6 + consumed;
            while (*lbl == ' ') lbl++;
            snprintf(ar->label, sizeof(ar->label), "%s", lbl);
            render_frame(app);
            if (!flush_or_warn(app->display, "ARROW")) g_quit = 1;
        }
        return;
    }
    if (strncmp(line, "PATH ", 5) == 0) {
        char col[16] = "cyan";
        double w = 3.0;
        int consumed = 0;
        if (sscanf(line + 5, "%15s %lf%n", col, &w, &consumed) >= 2) {
            if (app->n_paths == MAX_PATHS) {
                memmove(&app->paths[0], &app->paths[1], sizeof(OverlayPath) * (MAX_PATHS - 1));
                app->n_paths--;
            }
            OverlayPath *p = &app->paths[app->n_paths];
            p->n_pts = 0;
            p->width = w;
            snprintf(p->color, sizeof(p->color), "%s", col);
            const char *cur = line + 5 + consumed;
            while (p->n_pts < MAX_PATH_PTS) {
                double px = 0.0, py = 0.0;
                int step = 0;
                if (sscanf(cur, "%lf %lf%n", &px, &py, &step) < 2 || step <= 0) {
                    break;
                }
                p->pts[p->n_pts++] = (Point2D){px, py};
                cur += step;
            }
            if (p->n_pts >= 2) {
                app->n_paths++;
                render_frame(app);
                if (!flush_or_warn(app->display, "PATH")) g_quit = 1;
            }
        }
        return;
    }
    if (strncmp(line, "RING ", 5) == 0) {
        double x = 0.0, y = 0.0, rad = 22.0;
        char col[16] = "cyan";
        int consumed = 0;
        if (sscanf(line + 5, "%lf %lf %lf %15s%n", &x, &y, &rad, col, &consumed) >= 4) {
            if (app->n_rings == MAX_RINGS) {
                memmove(&app->rings[0], &app->rings[1], sizeof(OverlayRing) * (MAX_RINGS - 1));
                app->n_rings--;
            }
            OverlayRing *rg = &app->rings[app->n_rings++];
            rg->x = x;
            rg->y = y;
            rg->radius = rad;
            snprintf(rg->color, sizeof(rg->color), "%s", col);
            const char *lbl = line + 5 + consumed;
            while (*lbl == ' ') lbl++;
            snprintf(rg->label, sizeof(rg->label), "%s", lbl);
            render_frame(app);
            if (!flush_or_warn(app->display, "RING")) g_quit = 1;
        }
        return;
    }
    if (strncmp(line, "STATUS ", 7) == 0) {
        char st[16] = "working";
        int consumed = 0;
        if (sscanf(line + 7, "%15s%n", st, &consumed) >= 1) {
            snprintf(app->status_state, sizeof(app->status_state), "%s", st);
            const char *txt = line + 7 + consumed;
            while (*txt == ' ') txt++;
            snprintf(app->status_text, sizeof(app->status_text), "%s", txt);
            render_frame(app);
            if (!flush_or_warn(app->display, "STATUS")) g_quit = 1;
        }
        return;
    }
}

static void destroy_globals(App *app) {
    if (app->layer_surface) {
        zwlr_layer_surface_v1_destroy(app->layer_surface);
        app->layer_surface = NULL;
    }
    if (app->surface) {
        wl_surface_destroy(app->surface);
        app->surface = NULL;
    }
    if (app->layer_shell) {
        zwlr_layer_shell_v1_destroy(app->layer_shell);
        app->layer_shell = NULL;
    }
    if (app->shm) {
        wl_shm_destroy(app->shm);
        app->shm = NULL;
    }
    if (app->compositor) {
        wl_compositor_destroy(app->compositor);
        app->compositor = NULL;
    }
    if (app->registry) {
        wl_registry_destroy(app->registry);
        app->registry = NULL;
    }
    if (app->display) {
        wl_display_disconnect(app->display);
        app->display = NULL;
    }
}

int main(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    sa.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &sa, NULL);

    App app;
    memset(&app, 0, sizeof(app));
    snprintf(app.status_state, sizeof(app.status_state), "working");

    app.display = wl_display_connect(NULL);
    if (!app.display) {
        fprintf(stderr, "seatbox_overlay: cannot connect to Wayland display\n");
        return 1;
    }
    app.registry = wl_display_get_registry(app.display);
    wl_registry_add_listener(app.registry, &reg_listener, &app);
    if (!bounded_roundtrip(app.display, 2000)) {
        fprintf(stderr, "seatbox_overlay: registry roundtrip timed out\n");
        destroy_globals(&app);
        return 1;
    }

    if (!app.compositor || !app.shm || !app.layer_shell) {
        fprintf(stderr, "seatbox_overlay: compositor lacks zwlr_layer_shell_v1\n");
        destroy_globals(&app);
        return 1;
    }

    app.surface = wl_compositor_create_surface(app.compositor);
    /* Empty input region -> 100% click-through! Never steals mouse or focus. */
    struct wl_region *empty = wl_compositor_create_region(app.compositor);
    wl_surface_set_input_region(app.surface, empty);
    wl_region_destroy(empty);

    app.layer_surface = zwlr_layer_shell_v1_get_layer_surface(
        app.layer_shell, app.surface, NULL,
        ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY, "seatbox-overlay");
    zwlr_layer_surface_v1_set_size(app.layer_surface, 0, 0);
    zwlr_layer_surface_v1_set_anchor(
        app.layer_surface,
        ZWLR_LAYER_SURFACE_V1_ANCHOR_TOP | ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM |
        ZWLR_LAYER_SURFACE_V1_ANCHOR_LEFT | ZWLR_LAYER_SURFACE_V1_ANCHOR_RIGHT);
    zwlr_layer_surface_v1_set_exclusive_zone(app.layer_surface, -1);
    zwlr_layer_surface_v1_set_keyboard_interactivity(app.layer_surface, 0);
    zwlr_layer_surface_v1_add_listener(app.layer_surface, &layer_listener, &app);

    wl_surface_commit(app.surface);
    if (!bounded_roundtrip(app.display, 2000)) {
        fprintf(stderr, "seatbox_overlay: initial layer configure roundtrip timed out\n");
        destroy_shm_buf(&app.bufs[0]);
        destroy_shm_buf(&app.bufs[1]);
        destroy_globals(&app);
        return 1;
    }

    if (!app.configured && !bounded_roundtrip(app.display, 2000)) {
        fprintf(stderr, "seatbox_overlay: layer configure roundtrip timed out\n");
        destroy_shm_buf(&app.bufs[0]);
        destroy_shm_buf(&app.bufs[1]);
        destroy_globals(&app);
        return 1;
    }
    printf("READY %d %d\n", app.width, app.height);
    fflush(stdout);

    int wl_fd = wl_display_get_fd(app.display);
    size_t in_cap = 4096;
    char *in_buf = malloc(in_cap);
    if (!in_buf) {
        fprintf(stderr, "seatbox_overlay: out of memory\n");
        destroy_shm_buf(&app.bufs[0]);
        destroy_shm_buf(&app.bufs[1]);
        destroy_globals(&app);
        return 1;
    }
    size_t in_used = 0;
    bool dropping_line = false;

    while (!g_quit) {
        if (wl_display_dispatch_pending(app.display) < 0) break;
        if (!flush_or_warn(app.display, "loop")) break;

        struct pollfd fds[2];
        fds[0].fd = STDIN_FILENO;
        fds[0].events = POLLIN;
        fds[1].fd = wl_fd;
        fds[1].events = POLLIN;

        int rc = poll(fds, 2, 100);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (fds[1].revents & POLLIN) {
            if (wl_display_dispatch(app.display) < 0) break;
        }
        if (fds[0].revents & (POLLHUP | POLLERR)) {
            if (!(fds[0].revents & POLLIN)) break;
        }
        if (fds[0].revents & POLLIN) {
            if (!dropping_line && in_used + 1 >= in_cap) {
                if (in_cap >= MAX_CMD_LINE + 1) {
                    dropping_line = true;
                    in_used = 0;
                } else {
                    size_t next_cap = in_cap * 2;
                    if (next_cap > MAX_CMD_LINE + 1) next_cap = MAX_CMD_LINE + 1;
                    char *grown = realloc(in_buf, next_cap);
                    if (!grown) {
                        fprintf(stderr, "seatbox_overlay: out of memory growing command buffer\n");
                        break;
                    }
                    in_buf = grown;
                    in_cap = next_cap;
                }
            }
            size_t avail = in_cap - 1 - in_used;
            ssize_t n = read(STDIN_FILENO, in_buf + in_used, avail);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            in_used += (size_t)n;
            in_buf[in_used] = '\0';

            char *start = in_buf;
            char *nl = NULL;
            while ((nl = memchr(start, '\n', (size_t)(in_buf + in_used - start))) != NULL) {
                *nl = '\0';
                if (dropping_line) {
                    dropping_line = false;
                    printf("ERR LINE_TOO_LONG\n");
                    fflush(stdout);
                } else {
                    handle_command(&app, start);
                }
                start = nl + 1;
            }
            size_t rem = (size_t)(in_buf + in_used - start);
            if (dropping_line) {
                in_used = 0;
            } else if (rem >= MAX_CMD_LINE) {
                dropping_line = true;
                in_used = 0;
            } else {
                if (rem > 0 && start != in_buf) {
                    memmove(in_buf, start, rem);
                }
                in_used = rem;
                in_buf[in_used] = '\0';
            }
        }
    }

    free(in_buf);
    destroy_shm_buf(&app.bufs[0]);
    destroy_shm_buf(&app.bufs[1]);
    destroy_globals(&app);
    return 0;
}
