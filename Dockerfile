# Multi-stage deterministic image for macOS, GNOME, KDE, and Linux servers.
# Boots a self-contained headless Sway seat + C99 seatbox_wl + GTK3/AT-SPI2 with zero host Wayland.
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      gcc libc6-dev make pkg-config \
      libwayland-dev wayland-protocols libwayland-bin \
      libxkbcommon-dev libturbojpeg0-dev libcairo2-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY native ./native
RUN make -C native clean && make -C native -j4 all

FROM ubuntu:24.04 AS runtime

LABEL org.opencontainers.image.source="https://github.com/zerofd/seatbox"
LABEL org.opencontainers.image.description="Low-latency C99 Wayland/wlroots computer-use daemon, semantic action router, and isolated headless Sway seat"
LABEL org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    WLR_BACKENDS=headless \
    WLR_RENDERER=pixman \
    WLR_LIBINPUT_NO_DEVICES=1 \
    SEATBOX_WL_BIN=/usr/local/bin/seatbox_wl \
    SEATBOX_OVERLAY_BIN=/usr/local/bin/seatbox_overlay

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      python3 python3-pip \
      sway dbus dbus-x11 wl-clipboard at-spi2-core \
      python3-gi python3-gi-cairo gir1.2-gtk-3.0 gir1.2-atspi-2.0 fonts-dejavu-core \
      libwayland-client0 libturbojpeg libxkbcommon0 libcairo2 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/native/seatbox_wl /usr/local/bin/seatbox_wl
COPY --from=builder /src/native/seatbox_overlay /usr/local/bin/seatbox_overlay

WORKDIR /app
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY seatbox ./seatbox
COPY scripts/docker_smoke.py ./scripts/docker_smoke.py

RUN python3 -m pip install --break-system-packages --no-cache-dir .

CMD ["python3", "/app/scripts/docker_smoke.py"]
