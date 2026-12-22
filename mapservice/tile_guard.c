#include <stddef.h>
#include <string.h>
#include <stdio.h>

/* Hook only resolved vector tiles. The host returns an opaque local URL. */
typedef int (*route_fn)(const char *, char *, size_t);
static route_fn route;
void nova_tile_guard(route_fn fn) { route = fn; }
extern int __real_dos_mapbox_url(const char *, const char *, char *, size_t);

int __wrap_dos_mapbox_url(const char *url, const char *token, char *out, size_t cap) {
    int status = __real_dos_mapbox_url(url, token, out, cap);
    const char *source = status == 1 ? out : url;
    if (route && source && status >= 0 && strstr(source, ".pbf") && strstr(source, "/v4/")) {
        char local[256];
        if (route(source, local, sizeof local) && strlen(local) < cap) {
            memcpy(out, local, strlen(local) + 1);
            return 1;
        }
    }
    return status;
}
