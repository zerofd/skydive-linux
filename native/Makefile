CC ?= gcc
WAYLAND_SCANNER ?= wayland-scanner
CFLAGS = -O2 -Wall -Wextra -Werror -fstack-protector-strong -D_FORTIFY_SOURCE=2 -I.
LDFLAGS = -Wl,-z,relro,-z,now
ASAN_CFLAGS = -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I.
LIBS = -lwayland-client -lturbojpeg -lxkbcommon -lm -lrt
OVERLAY_LIBS = -lwayland-client -lcairo -lm

PROTOS = \
	wlr-screencopy-unstable-v1 \
	wlr-virtual-pointer-unstable-v1 \
	virtual-keyboard-unstable-v1 \
	xdg-output-unstable-v1

OVERLAY_PROTOS = \
	xdg-shell \
	wlr-layer-shell-unstable-v1

PROTO_HDRS = $(patsubst %,gen/%-client-protocol.h,$(PROTOS))
PROTO_SRCS = $(patsubst %,gen/%-protocol.c,$(PROTOS))
WL_HDRS = seatbox_wl_protocol.h seatbox_wl_input.h seatbox_wl_capture.h

OVERLAY_HDRS = $(patsubst %,gen/%-client-protocol.h,$(OVERLAY_PROTOS))
OVERLAY_SRCS = $(patsubst %,gen/%-protocol.c,$(OVERLAY_PROTOS))

HAS_CAIRO := $(shell pkg-config --exists cairo 2>/dev/null && echo 1 || echo 0)
ALL_TARGETS = seatbox_wl
ASAN_TARGETS = seatbox_wl_asan
ifneq ($(wildcard seatbox_overlay.c),)
ifeq ($(HAS_CAIRO),1)
ALL_TARGETS += seatbox_overlay
ASAN_TARGETS += seatbox_overlay_asan
endif
endif

.PHONY: all overlay asan clean

all: $(ALL_TARGETS)

overlay: seatbox_overlay

asan: $(ASAN_TARGETS)
ifeq ($(HAS_CAIRO),1)
	@echo "Built ASan targets: $(ASAN_TARGETS)"
else
	@echo "Built ASan targets: $(ASAN_TARGETS) (skipped seatbox_overlay_asan: cairo not found)"
endif

gen:
	mkdir -p gen

gen/%-client-protocol.h: protocols/%.xml | gen
	$(WAYLAND_SCANNER) client-header $< $@.tmp && mv -f $@.tmp $@

gen/%-protocol.c: protocols/%.xml | gen
	$(WAYLAND_SCANNER) private-code $< $@.tmp && mv -f $@.tmp $@

seatbox_wl: seatbox_wl.c $(WL_HDRS) $(PROTO_HDRS) $(PROTO_SRCS)
	$(CC) $(CFLAGS) seatbox_wl.c $(PROTO_SRCS) -o $@.tmp $(LDFLAGS) $(LIBS) && mv -f $@.tmp $@

seatbox_wl_asan: seatbox_wl.c $(WL_HDRS) $(PROTO_HDRS) $(PROTO_SRCS)
	$(CC) $(ASAN_CFLAGS) seatbox_wl.c $(PROTO_SRCS) -o $@.tmp $(LIBS) && mv -f $@.tmp $@

seatbox_overlay: seatbox_overlay.c $(OVERLAY_HDRS) $(OVERLAY_SRCS)
	$(CC) $(CFLAGS) seatbox_overlay.c $(OVERLAY_SRCS) -o $@.tmp $(LDFLAGS) $(OVERLAY_LIBS) && mv -f $@.tmp $@

seatbox_overlay_asan: seatbox_overlay.c $(OVERLAY_HDRS) $(OVERLAY_SRCS)
	$(CC) $(ASAN_CFLAGS) seatbox_overlay.c $(OVERLAY_SRCS) -o $@.tmp $(OVERLAY_LIBS) && mv -f $@.tmp $@

clean:
	rm -rf seatbox_wl seatbox_wl.tmp seatbox_wl_asan seatbox_wl_asan.tmp seatbox_overlay seatbox_overlay.tmp seatbox_overlay_asan seatbox_overlay_asan.tmp gen
