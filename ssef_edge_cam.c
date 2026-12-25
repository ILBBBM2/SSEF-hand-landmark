#define _GNU_SOURCE
#include <arpa/inet.h>
#include <ctype.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define CAM_W 640
#define CAM_H 480
#define CAM_BYTES (CAM_W * CAM_H * 3)
#define MAX_JPG_SIZE (256 * 1024)
#define JPEG_QUALITY 60

static volatile int g_running = 1;
static void on_sigint(int sig) { (void)sig; g_running = 0; }

static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint8_t g_jpg[MAX_JPG_SIZE];
static size_t g_jpg_len = 0;
static uint64_t g_seq = 0;
static volatile uint64_t g_last_client_ms = 0;

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000ULL);
}

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} jpg_writer_t;

static void jpg_write_cb(void *ctx, void *data, int size) {
    jpg_writer_t *w = (jpg_writer_t *)ctx;
    if (size > 0 && w->len + (size_t)size <= w->cap) {
        memcpy(w->buf + w->len, data, (size_t)size);
        w->len += (size_t)size;
    }
}

static const char *mime_for(const char *path) {
    const char *ext = strrchr(path, '.');
    if (!ext) return "application/octet-stream";
    if (strcmp(ext, ".html") == 0) return "text/html";
    if (strcmp(ext, ".js") == 0 || strcmp(ext, ".mjs") == 0) return "application/javascript";
    if (strcmp(ext, ".css") == 0) return "text/css";
    if (strcmp(ext, ".json") == 0 || strcmp(ext, ".webmanifest") == 0) return "application/manifest+json";
    if (strcmp(ext, ".svg") == 0) return "image/svg+xml";
    if (strcmp(ext, ".png") == 0) return "image/png";
    if (strcmp(ext, ".wasm") == 0) return "application/wasm";
    return "application/octet-stream";
}

static void url_decode_safe(const char *src, char *dst, size_t max_len) {
    size_t di = 0;
    for (size_t i = 0; src[i] && di + 1 < max_len; i++) {
        char c = src[i];
        if (c == '+') {
            c = ' ';
        } else if (c == '%' && isxdigit((unsigned char)src[i + 1]) && isxdigit((unsigned char)src[i + 2])) {
            char hex[3] = { src[i + 1], src[i + 2], 0 };
            c = (char)strtol(hex, NULL, 16);
            i += 2;
        }
        if (isalnum((unsigned char)c) || c == ' ' || c == '.' || c == ',' || c == '?' || c == '!' || c == '\'') {
            dst[di++] = c;
        }
    }
    dst[di] = '\0';
}

static size_t parse_content_length(const char *hdr) {
    const char *p = hdr;
    while ((p = strchr(p, '\n')) != NULL) {
        p++;
        if (strncasecmp(p, "Content-Length:", 15) == 0) {
            p += 15;
            while (*p == ' ' || *p == '\t') p++;
            long v = strtol(p, NULL, 10);
            return v > 0 ? (size_t)v : 0;
        }
    }
    return 0;
}

static void handle_speak(int cli, const char *method, const char *url_path,
                         const char *hdr, const char *body_init, size_t body_init_len) {
    if (strcmp(method, "POST") == 0) {
        size_t clen = parse_content_length(hdr);
        if (clen > 0 && clen <= 4 * 1024 * 1024) {
            FILE *wf = fopen("/tmp/ssef_tts.wav", "wb");
            if (wf) {
                size_t first = body_init_len < clen ? body_init_len : clen;
                if (first > 0) fwrite(body_init, 1, first, wf);
                size_t rem = clen - first;
                uint8_t buf[8192];
                while (rem > 0) {
                    size_t want = rem < sizeof(buf) ? rem : sizeof(buf);
                    ssize_t n = recv(cli, buf, want, 0);
                    if (n <= 0) break;
                    fwrite(buf, 1, (size_t)n, wf);
                    rem -= (size_t)n;
                }
                fclose(wf);
                int rc = system("killall -q aplay 2>/dev/null; aplay -q -D plughw:0,0 /tmp/ssef_tts.wav >/dev/null 2>&1 &");
                (void)rc;
            }
        }
    } else {
        (void)url_path;
    }

    const char *resp =
        "HTTP/1.1 200 OK\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: 11\r\n\r\n"
        "{\"ok\":true}";
    send(cli, resp, strlen(resp), MSG_NOSIGNAL);
}

static void serve_static_file(int cli, const char *url_path) {
    char clean[256] = {0};
    const char *q = strchr(url_path, '?');
    size_t len = q ? (size_t)(q - url_path) : strlen(url_path);
    if (len >= sizeof(clean)) len = sizeof(clean) - 1;
    memcpy(clean, url_path, len);

    if (strcmp(clean, "/") == 0) strcpy(clean, "/index.html");
    if (strstr(clean, "..")) { close(cli); return; }

    char fpath[512];
    snprintf(fpath, sizeof(fpath), "/userdata/www%s", clean);
    FILE *f = fopen(fpath, "rb");
    if (!f) {
        const char *nf = "HTTP/1.1 404 Not Found\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 9\r\n\r\nNot Found";
        send(cli, nf, strlen(nf), MSG_NOSIGNAL);
        return;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);

    char hdr[320];
    int hn = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %ld\r\n"
        "Cache-Control: no-store\r\n\r\n",
        mime_for(fpath), sz);
    send(cli, hdr, (size_t)hn, MSG_NOSIGNAL);

    uint8_t buf[16384];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        if (send(cli, buf, n, MSG_NOSIGNAL) <= 0) break;
    }
    fclose(f);
}

#include "oled_hud.h"

static void parse_json_str(const char *buf, const char *key, char *out, size_t out_sz) {
    out[0] = '\0';
    char pat[32];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return;
    p = strchr(p + strlen(pat), ':');
    if (!p) return;
    while (*p == ':' || *p == ' ' || *p == '\t') p++;
    if (*p != '"') return;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < out_sz) out[i++] = *p++;
    out[i] = '\0';
}

static int parse_json_int(const char *buf, const char *key, int def_val) {
    char pat[32];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(buf, pat);
    if (!p) return def_val;
    p = strchr(p + strlen(pat), ':');
    if (!p) return def_val;
    while (*p == ':' || *p == ' ' || *p == '\t') p++;
    int val = def_val;
    sscanf(p, "%d", &val);
    return val;
}

static void handle_hud(int cli, const char *body_init, size_t body_init_len) {
    char body[512] = {0};
    size_t n = body_init_len < sizeof(body) - 1 ? body_init_len : sizeof(body) - 1;
    if (n > 0) memcpy(body, body_init, n);
    if (n == 0) {
        ssize_t r = recv(cli, body, sizeof(body) - 1, 0);
        if (r > 0) body[r] = '\0';
    }
    char sign[16] = {0}, status[24] = {0};
    parse_json_str(body, "sign", sign, sizeof(sign));
    parse_json_str(body, "status", status, sizeof(status));
    int conf = parse_json_int(body, "conf", 0);
    int prog = parse_json_int(body, "progress", 0);
    oled_draw_hud(sign[0] ? sign : "-", conf, prog, status[0] ? status : "HOLD SIGN");

    const char *ok =
        "HTTP/1.1 200 OK\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: 11\r\n\r\n"
        "{\"ok\":true}";
    send(cli, ok, strlen(ok), MSG_NOSIGNAL);
}

static void *client_thread(void *arg) {
    int cli = (int)(intptr_t)arg;
    char req[2048] = {0};
    size_t req_len = 0;
    char *hdr_end = NULL;
    while (req_len < sizeof(req) - 1) {
        ssize_t n = recv(cli, req + req_len, sizeof(req) - 1 - req_len, 0);
        if (n <= 0) break;
        req_len += (size_t)n;
        req[req_len] = '\0';
        hdr_end = strstr(req, "\r\n\r\n");
        if (hdr_end) break;
    }
    if (req_len == 0) { close(cli); return NULL; }

    const char *body_init = hdr_end ? (hdr_end + 4) : (req + req_len);
    size_t body_init_len = (size_t)((req + req_len) - body_init);

    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);

    if (strcmp(method, "OPTIONS") == 0) {
        const char *opt =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type\r\n"
            "Content-Length: 0\r\n\r\n";
        send(cli, opt, strlen(opt), MSG_NOSIGNAL);
        close(cli);
        return NULL;
    }

    if (strcmp(path, "/stream") == 0) {
        g_last_client_ms = now_ms();
        const char *hdr =
            "HTTP/1.1 200 OK\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-cache\r\n\r\n";
        if (send(cli, hdr, strlen(hdr), MSG_NOSIGNAL) > 0) {
            uint8_t *local_jpg = malloc(MAX_JPG_SIZE);
            uint64_t last_seq = 0;
            while (g_running && local_jpg) {
                g_last_client_ms = now_ms();
                pthread_mutex_lock(&g_mtx);
                uint64_t cur = g_seq;
                size_t jlen = g_jpg_len;
                if (cur != last_seq && jlen > 0) memcpy(local_jpg, g_jpg, jlen);
                pthread_mutex_unlock(&g_mtx);

                if (cur == last_seq || jlen == 0) { usleep(8000); continue; }
                last_seq = cur;

                char part[128];
                int pn = snprintf(part, sizeof(part),
                    "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
                    jlen);
                if (send(cli, part, (size_t)pn, MSG_NOSIGNAL) <= 0) break;
                if (send(cli, local_jpg, jlen, MSG_NOSIGNAL) <= 0) break;
                if (send(cli, "\r\n", 2, MSG_NOSIGNAL) <= 0) break;
            }
            free(local_jpg);
        }
    } else if (strncmp(path, "/frame.jpg", 10) == 0) {
        g_last_client_ms = now_ms();
        uint8_t *local_jpg = malloc(MAX_JPG_SIZE);
        pthread_mutex_lock(&g_mtx);
        size_t jlen = g_jpg_len;
        if (jlen > 0 && local_jpg) memcpy(local_jpg, g_jpg, jlen);
        pthread_mutex_unlock(&g_mtx);
        if (jlen > 0 && local_jpg) {
            char hdr[256];
            int hn = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\nCache-Control: no-store\r\n\r\n", jlen);
            send(cli, hdr, (size_t)hn, MSG_NOSIGNAL);
            send(cli, local_jpg, jlen, MSG_NOSIGNAL);
        } else {
            const char *nf = "HTTP/1.1 503 Not Ready\r\nContent-Length: 0\r\n\r\n";
            send(cli, nf, strlen(nf), MSG_NOSIGNAL);
        }
        free(local_jpg);
    } else if (strncmp(path, "/hud", 4) == 0) {
        handle_hud(cli, body_init, body_init_len);
    } else if (strncmp(path, "/speak", 6) == 0) {
        handle_speak(cli, method, path, req, body_init, body_init_len);
    } else {
        serve_static_file(cli, path);
    }
    close(cli);
    return NULL;
}

static void play_startup_chime(void) {
    FILE *f = fopen("/tmp/ssef_boot.wav", "wb");
    if (!f) return;
    const int sr = 16000;
    const int n1 = 2240; /* 140 ms @ 523.25 Hz (C5) */
    const int gap = 480; /* 30 ms pause */
    const int n2 = 3200; /* 200 ms @ 783.99 Hz (G5) */
    const int total = n1 + gap + n2;
    const unsigned int data_bytes = (unsigned int)(total * 2);
    const unsigned int riff_size = 36 + data_bytes;
    unsigned char hdr[44] = {
        'R','I','F','F',
        (unsigned char)(riff_size & 0xff), (unsigned char)((riff_size >> 8) & 0xff),
        (unsigned char)((riff_size >> 16) & 0xff), (unsigned char)((riff_size >> 24) & 0xff),
        'W','A','V','E','f','m','t',' ',
        16,0,0,0, 1,0, 1,0,
        (unsigned char)(sr & 0xff), (unsigned char)((sr >> 8) & 0xff), 0,0,
        (unsigned char)((sr*2) & 0xff), (unsigned char)(((sr*2) >> 8) & 0xff), 0,0,
        2,0, 16,0,
        'd','a','t','a',
        (unsigned char)(data_bytes & 0xff), (unsigned char)((data_bytes >> 8) & 0xff),
        (unsigned char)((data_bytes >> 16) & 0xff), (unsigned char)((data_bytes >> 24) & 0xff)
    };
    fwrite(hdr, 1, 44, f);
    for (int i = 0; i < total; i++) {
        short sample = 0;
        if (i < n1) {
            double env = (i < 160) ? (i / 160.0) : ((n1 - i < 240) ? ((n1 - i) / 240.0) : 1.0);
            sample = (short)(13000.0 * env * sin(2.0 * 3.141592653589793 * 523.25 * i / sr));
        } else if (i >= n1 + gap) {
            int j = i - (n1 + gap);
            double env = (j < 160) ? (j / 160.0) : ((n2 - j < 320) ? ((n2 - j) / 320.0) : 1.0);
            sample = (short)(14500.0 * env * sin(2.0 * 3.141592653589793 * 783.99 * j / sr));
        }
        fwrite(&sample, sizeof(short), 1, f);
    }
    fclose(f);
    int rc = system("aplay -q -D plughw:0,0 /tmp/ssef_boot.wav >/dev/null 2>&1 &");
    (void)rc;
}

int main(void) {
    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);
    int vrc = system("amixer cset name='DAC LINEOUT Volume' 28 >/dev/null 2>&1");
    play_startup_chime();
    oled_init();
    (void)vrc;

    void *cam_lib = dlopen("/userdata/libssef_capture_rgb.so", RTLD_NOW);
    if (!cam_lib) return 1;
    int (*ssef_rgb_init)(void) = dlsym(cam_lib, "ssef_rgb_init");
    int (*ssef_rgb_get_frame)(uint8_t *) = dlsym(cam_lib, "ssef_rgb_get_frame");
    void (*ssef_rgb_close)(void) = dlsym(cam_lib, "ssef_rgb_close");

    if (ssef_rgb_init() != 0) return 1;

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(8080);
    bind(srv, (struct sockaddr *)&addr, sizeof(addr));
    listen(srv, 8);
    printf("[HYBRID EDGE MJPEG] Ready on http://0.0.0.0:8080 (On-demand 18 FPS)\n");

    uint8_t *cam_buf = malloc(CAM_BYTES);
    uint8_t *tmp_jpg = malloc(MAX_JPG_SIZE);
    uint64_t last_encode_ms = 0;

    while (g_running) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        struct timeval tv = {0, 0};
        if (select(srv + 1, &rfds, NULL, NULL, &tv) > 0) {
            int cli = accept(srv, NULL, NULL);
            if (cli >= 0) {
                pthread_t tid;
                pthread_create(&tid, NULL, client_thread, (void *)(intptr_t)cli);
                pthread_detach(tid);
            }
        }

        uint64_t t = now_ms();
        /* Pause capture & JPEG compression completely when no client is active */
        if (last_encode_ms != 0 && (t - g_last_client_ms > 2000)) {
            usleep(50000);
            continue;
        }
        /* Gate capture + encode to ~20 FPS (50ms) BEFORE touching RGA/VI buffers */
        if (last_encode_ms != 0 && (t - last_encode_ms < 50)) {
            usleep(8000);
            continue;
        }

        static int logged_ok = 0;
        static int (*fn_mjpeg)(uint8_t *, size_t) = NULL;
        static int mjpeg_init = 0;
        if (!mjpeg_init) {
            void *h = dlopen("/userdata/libssef_capture_rgb.so", RTLD_LAZY | RTLD_NOLOAD);
            if (!h) h = dlopen("/userdata/libssef_capture_rgb.so", RTLD_LAZY);
            if (h) fn_mjpeg = (int (*)(uint8_t *, size_t))dlsym(h, "ssef_mjpeg_get_frame");
            mjpeg_init = 1;
        }
        if (fn_mjpeg) {
            int jlen = fn_mjpeg(tmp_jpg, MAX_JPG_SIZE);
            if (jlen <= 0) { static int ec=0; if (ec++ < 10) { printf("[CAM] mjpeg err=%d\n", jlen); fflush(stdout); } usleep(10000); continue; }
            if (!logged_ok) {
                printf("[CAM] First HW-VENC MJPEG frame captured! (bytes=%d)\n", jlen);
                fflush(stdout);
                logged_ok = 1;
            }
            last_encode_ms = now_ms();
            pthread_mutex_lock(&g_mtx);
            memcpy(g_jpg, tmp_jpg, (size_t)jlen);
            g_jpg_len = (size_t)jlen;
            g_seq++;
            pthread_mutex_unlock(&g_mtx);
            continue;
        }
        int fret = ssef_rgb_get_frame(cam_buf);
        if (fret != CAM_BYTES && fret != 0) {
            usleep(10000);
            continue;
        }
        if (!logged_ok) {
            printf("[CAM] First valid frame captured! (ret=%d)\n", fret);
            fflush(stdout);
            logged_ok = 1;
        }
        last_encode_ms = now_ms();

        jpg_writer_t w = { tmp_jpg, 0, MAX_JPG_SIZE };
        if (stbi_write_jpg_to_func(jpg_write_cb, &w, CAM_W, CAM_H, 3, cam_buf, JPEG_QUALITY) && w.len > 0) {
            pthread_mutex_lock(&g_mtx);
            memcpy(g_jpg, tmp_jpg, w.len);
            g_jpg_len = w.len;
            g_seq++;
            pthread_mutex_unlock(&g_mtx);
        }
    }

    ssef_rgb_close();
    free(cam_buf);
    free(tmp_jpg);
    close(srv);
    return 0;
}
