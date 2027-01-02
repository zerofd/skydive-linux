#ifndef SEATBOX_WL_INPUT_H
#define SEATBOX_WL_INPUT_H

/* ---------- Virtual keyboard keymap setup ---------- */
static const char *resolve_xkb_layout(void) {
    const char *env = getenv("SEATBOX_XKB_LAYOUT");
    if (!env || env[0] == '\0') return "us";
    size_t len = strlen(env);
    if (len > 32) return "us";
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)env[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '-')) {
            return "us";
        }
    }
    return env;
}

static bool setup_virtual_keyboard(AppState *st) {
    if (!st->vkbd_mgr || !st->seat) return false;
    st->vkbd = zwp_virtual_keyboard_manager_v1_create_virtual_keyboard(st->vkbd_mgr, st->seat);
    if (!st->vkbd) return false;

    struct xkb_context *ctx = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
    if (!ctx) {
        zwp_virtual_keyboard_v1_destroy(st->vkbd);
        st->vkbd = NULL;
        return false;
    }
    struct xkb_rule_names names = {
        .rules = NULL, .model = NULL, .layout = resolve_xkb_layout(), .variant = NULL, .options = NULL
    };
    struct xkb_keymap *km = xkb_keymap_new_from_names(ctx, &names, XKB_KEYMAP_COMPILE_NO_FLAGS);
    if (!km) {
        xkb_context_unref(ctx);
        zwp_virtual_keyboard_v1_destroy(st->vkbd);
        st->vkbd = NULL;
        return false;
    }
    char *str = xkb_keymap_get_as_string(km, XKB_KEYMAP_FORMAT_TEXT_V1);
    bool ok = false;
    if (str) {
        size_t len = strlen(str) + 1;
        int fd = memfd_create("seatbox-keymap", MFD_CLOEXEC);
        if (fd >= 0) {
            if (ftruncate(fd, (off_t)len) == 0 && write(fd, str, len) == (ssize_t)len) {
                lseek(fd, 0, SEEK_SET);
                zwp_virtual_keyboard_v1_keymap(st->vkbd, WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1, fd, (uint32_t)len);
                ok = true;
            }
            close(fd);
        }
        free(str);
    }
    xkb_keymap_unref(km);
    xkb_context_unref(ctx);
    if (!ok) {
        zwp_virtual_keyboard_v1_destroy(st->vkbd);
        st->vkbd = NULL;
    }
    return ok;
}

static bool parse_button_code(const char *name, uint32_t *code_out) {
    if (strcmp(name, "left") == 0) { *code_out = BTN_LEFT; return true; }
    if (strcmp(name, "right") == 0) { *code_out = BTN_RIGHT; return true; }
    if (strcmp(name, "middle") == 0) { *code_out = BTN_MIDDLE; return true; }
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(name, &end, 10);
    if (errno != 0 || end == name || *end != '\0' || v == 0 || v > UINT32_MAX) return false;
    *code_out = (uint32_t)v;
    return true;
}

static void logical_to_panel_pointer(int32_t tr, uint32_t x, uint32_t y,
                                     uint32_t lw, uint32_t lh,
                                     uint32_t *px_out, uint32_t *py_out,
                                     uint32_t *ex_out, uint32_t *ey_out) {
    switch (tr) {
        case WL_OUTPUT_TRANSFORM_90:
            *px_out = y;
            *py_out = lw - 1 - x;
            *ex_out = lh;
            *ey_out = lw;
            break;
        case WL_OUTPUT_TRANSFORM_180:
            *px_out = lw - 1 - x;
            *py_out = lh - 1 - y;
            *ex_out = lw;
            *ey_out = lh;
            break;
        case WL_OUTPUT_TRANSFORM_270:
            *px_out = lh - 1 - y;
            *py_out = x;
            *ex_out = lh;
            *ey_out = lw;
            break;
        case WL_OUTPUT_TRANSFORM_FLIPPED:
            *px_out = lw - 1 - x;
            *py_out = y;
            *ex_out = lw;
            *ey_out = lh;
            break;
        case WL_OUTPUT_TRANSFORM_FLIPPED_90:
            *px_out = y;
            *py_out = x;
            *ex_out = lh;
            *ey_out = lw;
            break;
        case WL_OUTPUT_TRANSFORM_FLIPPED_180:
            *px_out = x;
            *py_out = lh - 1 - y;
            *ex_out = lw;
            *ey_out = lh;
            break;
        case WL_OUTPUT_TRANSFORM_FLIPPED_270:
            *px_out = lh - 1 - y;
            *py_out = lw - 1 - x;
            *ex_out = lh;
            *ey_out = lw;
            break;
        default:
            *px_out = x;
            *py_out = y;
            *ex_out = lw;
            *ey_out = lh;
            break;
    }
}

#endif /* SEATBOX_WL_INPUT_H */
