#include "oled_hud.h"
#include <errno.h>
#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define DC_GPIO  52
#define RES_GPIO 53
#define SPI_DEV  "/dev/spidev0.0"

static int spi_fd = -1;
static uint8_t fb[1024];

static const uint8_t FONT5X7[][5] = {
    {0x00,0x00,0x00,0x00,0x00}, // ' ' (0)
    {0x08,0x08,0x08,0x08,0x08}, // '-' (1)
    {0x00,0x60,0x60,0x00,0x00}, // '.' (2)
    {0x00,0x36,0x36,0x00,0x00}, // ':' (3)
    {0x62,0x64,0x08,0x13,0x23}, // '%' (4)
    {0x3E,0x51,0x49,0x45,0x3E}, // '0' (5)
    {0x00,0x42,0x7F,0x40,0x00}, // '1' (6)
    {0x42,0x61,0x51,0x49,0x46}, // '2' (7)
    {0x21,0x41,0x45,0x4B,0x31}, // '3' (8)
    {0x18,0x14,0x12,0x7F,0x10}, // '4' (9)
    {0x27,0x45,0x45,0x45,0x39}, // '5' (10)
    {0x3C,0x4A,0x49,0x49,0x30}, // '6' (11)
    {0x01,0x71,0x09,0x05,0x03}, // '7' (12)
    {0x36,0x49,0x49,0x49,0x36}, // '8' (13)
    {0x06,0x49,0x49,0x29,0x1E}, // '9' (14)
    {0x7E,0x11,0x11,0x11,0x7E}, // 'A' (15)
    {0x7F,0x49,0x49,0x49,0x36}, // 'B' (16)
    {0x3E,0x41,0x41,0x41,0x22}, // 'C' (17)
    {0x7F,0x41,0x41,0x22,0x1C}, // 'D' (18)
    {0x7F,0x49,0x49,0x49,0x41}, // 'E' (19)
    {0x7F,0x09,0x09,0x09,0x01}, // 'F' (20)
    {0x3E,0x41,0x49,0x49,0x7A}, // 'G' (21)
    {0x7F,0x08,0x08,0x08,0x7F}, // 'H' (22)
    {0x00,0x41,0x7F,0x41,0x00}, // 'I' (23)
    {0x20,0x40,0x41,0x3F,0x01}, // 'J' (24)
    {0x7F,0x08,0x14,0x22,0x41}, // 'K' (25)
    {0x7F,0x40,0x40,0x40,0x40}, // 'L' (26)
    {0x7F,0x02,0x0C,0x02,0x7F}, // 'M' (27)
    {0x7F,0x04,0x08,0x10,0x7F}, // 'N' (28)
    {0x3E,0x41,0x41,0x41,0x3E}, // 'O' (29)
    {0x7F,0x09,0x09,0x09,0x06}, // 'P' (30)
    {0x3E,0x41,0x51,0x21,0x5E}, // 'Q' (31)
    {0x7F,0x09,0x19,0x29,0x46}, // 'R' (32)
    {0x46,0x49,0x49,0x49,0x31}, // 'S' (33)
    {0x01,0x01,0x7F,0x01,0x01}, // 'T' (34)
    {0x3F,0x40,0x40,0x40,0x3F}, // 'U' (35)
    {0x1F,0x20,0x40,0x20,0x1F}, // 'V' (36)
    {0x3F,0x40,0x38,0x40,0x3F}, // 'W' (37)
    {0x63,0x14,0x08,0x14,0x63}, // 'X' (38)
    {0x07,0x08,0x70,0x08,0x07}, // 'Y' (39)
    {0x61,0x51,0x49,0x45,0x43}  // 'Z' (40)
};

static int glyph_idx(char c) {
    if (c >= 'a' && c <= 'z') c -= 32;
    if (c == '-') return 1;
    if (c == '.') return 2;
    if (c == ':') return 3;
    if (c == '%') return 4;
    if (c >= '0' && c <= '9') return 5 + (c - '0');
    if (c >= 'A' && c <= 'Z') return 15 + (c - 'A');
    return 0;
}

static void gpio_export_out(int g) {
    char p[64], b[16];
    int fd = open("/sys/class/gpio/export", O_WRONLY);
    if (fd >= 0) { int n = snprintf(b, sizeof(b), "%d", g); write(fd, b, n); close(fd); }
    snprintf(p, sizeof(p), "/sys/class/gpio/gpio%d/direction", g);
    for (int i = 0; i < 20; i++) {
        fd = open(p, O_WRONLY);
        if (fd >= 0) { write(fd, "out", 3); close(fd); return; }
        usleep(20000);
    }
    fprintf(stderr, "[OLED] gpio%d direction open failed: %s\n", g, strerror(errno));
}

static void gpio_set(int g, int v) {
    char p[64];
    snprintf(p, sizeof(p), "/sys/class/gpio/gpio%d/value", g);
    int fd = open(p, O_WRONLY);
    if (fd < 0) {
        fprintf(stderr, "[OLED] gpio%d value open failed: %s\n", g, strerror(errno));
        return;
    }
    if (write(fd, v ? "1" : "0", 1) != 1)
        fprintf(stderr, "[OLED] gpio%d value write failed: %s\n", g, strerror(errno));
    close(fd);
}

static void px(int x, int y, int on) {
    if (x < 0 || x >= 128 || y < 0 || y >= 64) return;
    int idx = (y >> 3) * 128 + x;
    uint8_t m = 1u << (y & 7);
    if (on) fb[idx] |= m; else fb[idx] &= ~m;
}

static void draw_str(int x, int y, const char *s, int scale) {
    for (; *s; s++, x += 6 * scale) {
        const uint8_t *g = FONT5X7[glyph_idx(*s)];
        for (int col = 0; col < 5; col++)
            for (int row = 0; row < 7; row++)
                if (g[col] & (1u << row))
                    for (int dx = 0; dx < scale; dx++)
                        for (int dy = 0; dy < scale; dy++)
                            px(x + col * scale + dx, y + row * scale + dy, 1);
    }
}

static void flush_fb(void) {
    if (spi_fd < 0) return;
    gpio_set(DC_GPIO, 1);
    usleep(1000);
    size_t off = 0;
    while (off < sizeof(fb)) {
        ssize_t n = write(spi_fd, fb + off, sizeof(fb) - off);
        if (n <= 0) {
            fprintf(stderr, "[OLED] fb write failed: %s\n", strerror(errno));
            break;
        }
        off += (size_t)n;
    }
    static int logged = 0;
    if (!logged) {
        fprintf(stderr, "[OLED] first fb wrote=%zu/%zu\n", off, sizeof(fb));
        logged = 1;
    }
}

void oled_init(void) {
    gpio_export_out(DC_GPIO);
    gpio_export_out(RES_GPIO);
    gpio_set(RES_GPIO, 1); sleep(1);
    gpio_set(RES_GPIO, 0); sleep(1);
    gpio_set(RES_GPIO, 1); sleep(1);

    spi_fd = open(SPI_DEV, O_RDWR);
    if (spi_fd < 0) {
        fprintf(stderr, "[OLED] open %s failed: %s\n", SPI_DEV, strerror(errno));
        return;
    }
    uint8_t mode = 0, bits = 8; uint32_t spd = 1000000;
    if (ioctl(spi_fd, SPI_IOC_WR_MODE, &mode) < 0)
        fprintf(stderr, "[OLED] WR_MODE failed: %s\n", strerror(errno));
    if (ioctl(spi_fd, SPI_IOC_WR_BITS_PER_WORD, &bits) < 0)
        fprintf(stderr, "[OLED] WR_BITS_PER_WORD failed: %s\n", strerror(errno));
    if (ioctl(spi_fd, SPI_IOC_WR_MAX_SPEED_HZ, &spd) < 0)
        fprintf(stderr, "[OLED] WR_MAX_SPEED_HZ failed: %s\n", strerror(errno));
    uint8_t rmode = 255, rbits = 255; uint32_t rspd = 0;
    ioctl(spi_fd, SPI_IOC_RD_MODE, &rmode);
    ioctl(spi_fd, SPI_IOC_RD_BITS_PER_WORD, &rbits);
    ioctl(spi_fd, SPI_IOC_RD_MAX_SPEED_HZ, &rspd);
    fprintf(stderr, "[OLED] readback mode=%u bits=%u speed=%uHz\n", rmode, rbits, rspd);

    const uint8_t cmds[] = {
        0xAE, 0xD5,0xA0, 0xA8,0x3F, 0xD3,0x00, 0x40, 0x20,0x00,
        0x21,0x00,0x7F, 0x22,0x00,0x07,
        0xA1, 0xC8, 0xDA,0x12, 0x81,0xDF, 0xD9,0x82, 0xDB,0x34,
        0xA4, 0xA6, 0xAF
    };
    gpio_set(DC_GPIO, 0);
    usleep(1000);
    ssize_t wn = write(spi_fd, cmds, sizeof(cmds));
    fprintf(stderr, "[OLED] init %s wrote=%zd/%zu\n", SPI_DEV, wn, sizeof(cmds));
    usleep(100000);
    oled_draw_hud("-", 0, 0, "SSEF READY");
}

void oled_draw_hud(const char *sign, int conf_pct, int progress_pct, const char *status) {
    memset(fb, 0, sizeof(fb));
    if (conf_pct < 0) conf_pct = 0; if (conf_pct > 100) conf_pct = 100;
    if (progress_pct < 0) progress_pct = 0; if (progress_pct > 100) progress_pct = 100;

    char line[24];
    draw_str(44, 4, status && status[0] ? status : "GUESSING", 1);
    snprintf(line, sizeof(line), "CONF:%3d%%", conf_pct);
    draw_str(44, 20, line, 1);

    int scale = (strlen(sign) <= 1) ? 4 : (strlen(sign) <= 3 ? 2 : 1);
    int y_sign = (scale == 4) ? 6 : (scale == 2 ? 12 : 16);
    draw_str(4, y_sign, sign && sign[0] ? sign : "-", scale);

    for (int x = 4; x < 124; x++) { px(x, 44, 1); px(x, 59, 1); }
    for (int y = 44; y <= 59; y++) { px(4, y, 1); px(123, y, 1); }
    int fill_w = (116 * progress_pct) / 100;
    for (int x = 6; x < 6 + fill_w; x++)
        for (int y = 46; y <= 57; y++)
            px(x, y, 1);

    flush_fb();
}
