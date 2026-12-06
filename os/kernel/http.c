/* HTTP dashboard served by the kernel. */
#include "rudyos.h"

static const char *PAGE_HEAD =
"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
"<title>RudyOS Dashboard</title><style>"
":root{--bg:#0b0e14;--panel:#111722;--line:#1f2937;--text:#e6edf3;--muted:#8b98a9;"
"--accent:#37d67a;--accent2:#58a6ff;--warn:#f0b429}"
"*{box-sizing:border-box;margin:0;padding:0}"
"body{background:radial-gradient(1200px 600px at 20% -10%,#16223a 0%,var(--bg) 55%);"
"color:var(--text);font:14px/1.5 ui-sans-serif,system-ui,'Segoe UI',Roboto,sans-serif;"
"min-height:100vh;padding:28px}"
"header{display:flex;align-items:center;gap:14px;margin-bottom:22px}"
".logo{font:700 22px ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.5px}"
".logo span{color:var(--accent)}"
".pill{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);"
"background:#0f1622;border-radius:999px;padding:5px 12px;color:var(--muted);font-size:12px}"
".dot{width:8px;height:8px;border-radius:50%;background:var(--accent);"
"box-shadow:0 0 10px var(--accent)}"
".spacer{flex:1}.sub{color:var(--muted);font-size:12px}"
".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}"
".card{background:linear-gradient(180deg,#121a27,#0f1520);border:1px solid var(--line);"
"border-radius:14px;padding:18px}"
".card h2{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);"
"font-weight:600;margin-bottom:12px}"
".big{font:700 28px ui-monospace,Menlo,monospace}"
".row{display:flex;justify-content:space-between;gap:10px;padding:6px 0;"
"border-bottom:1px dashed #182130}.row:last-child{border-bottom:0}"
".k{color:var(--muted)}.v{font-family:ui-monospace,Menlo,monospace}"
".bar{height:8px;background:#0b1018;border:1px solid #1b2434;border-radius:6px;overflow:hidden;margin-top:10px}"
".bar i{display:block;height:100%;background:linear-gradient(90deg,var(--accent2),var(--accent))}"
".svc{display:flex;align-items:center;gap:10px;padding:7px 0}"
".svc b{font-weight:600}.ok{color:var(--accent)}"
"footer{margin-top:22px;color:var(--muted);font-size:12px}"
"code{background:#0d1420;border:1px solid var(--line);padding:1px 6px;border-radius:6px}"
"</style></head><body>"
"<header><div class=\"logo\">Rudy<span>OS</span></div>"
"<div class=\"pill\"><span class=\"dot\"></span> kernel online</div>"
"<div class=\"spacer\"></div>"
"<div class=\"sub\">from-scratch x86_64 server kernel</div></header>";

static const char *PAGE_TAIL =
"<footer>Served directly by the RudyOS kernel HTTP stack &middot; "
"<code>GET /api/status</code> &middot; <code>GET /</code></footer>"
"<script>"
"async function tick(){try{const r=await fetch('/api/status');const j=await r.json();"
"document.getElementById('up').textContent=j.uptime;"
"document.getElementById('rx').textContent=j.rx;"
"document.getElementById('tx').textContent=j.tx;"
"document.getElementById('http').textContent=j.http;"
"document.getElementById('memv').textContent=j.mem_mb+' MB';"
"}catch(e){}}"
"setInterval(tick,2000);tick();"
"</script></body></html>";

static void fmt_uptime(char *out, usize n)
{
    u64 s = timer_ms() / 1000;
    ksnprintf(out, n, "%u d %02u:%02u:%02u", (unsigned)(s / 86400),
              (unsigned)((s % 86400) / 3600), (unsigned)((s % 3600) / 60),
              (unsigned)(s % 60));
}

static int build_body(char *out, int max)
{
    char up[32];
    char macbuf[24] = "00:00:00:00:00:00";
    fmt_uptime(up, sizeof(up));
    extern void net_mac_str(char *out);
    net_mac_str(macbuf);

    int n = ksnprintf(out, (usize)max,
        "%s"
        "<div class=\"grid\">"
        "<div class=\"card\"><h2>System</h2>"
        "<div class=\"big\">%s</div><div class=\"sub\">uptime</div>"
        "<div class=\"row\"><span class=\"k\">kernel</span><span class=\"v\">0.3.0 x86_64</span></div>"
        "<div class=\"row\"><span class=\"k\">mode</span><span class=\"v\">ring 0, single space</span></div>"
        "<div class=\"row\"><span class=\"k\">display</span><span class=\"v\">%ux%u @32bpp</span></div>"
        "</div>"
        "<div class=\"card\"><h2>Network</h2>"
        "<div class=\"row\"><span class=\"k\">eth0</span><span class=\"v\">10.0.2.15/24</span></div>"
        "<div class=\"row\"><span class=\"k\">mac</span><span class=\"v\">%s</span></div>"
        "<div class=\"row\"><span class=\"k\">rx packets</span><span class=\"v\" id=\"rx\">%u</span></div>"
        "<div class=\"row\"><span class=\"k\">tx packets</span><span class=\"v\" id=\"tx\">%u</span></div>"
        "<div class=\"row\"><span class=\"k\">http served</span><span class=\"v\" id=\"http\">%u</span></div>"
        "</div>"
        "<div class=\"card\"><h2>Memory</h2>"
        "<div class=\"big\" id=\"memv\">%u MB</div><div class=\"sub\">usable E820 memory</div>"
        "<div class=\"bar\"><i style=\"width:%u%%\"></i></div>"
        "<div class=\"row\"><span class=\"k\">total</span><span class=\"v\">%u MB</span></div>"
        "<div class=\"row\"><span class=\"k\">heap</span><span class=\"v\">identity mapped</span></div>"
        "</div>"
        "<div class=\"card\"><h2>Services</h2>"
        "<div class=\"svc\"><b>kernel</b><span class=\"ok\">running</span></div>"
        "<div class=\"svc\"><b>framebuffer gui</b><span class=\"ok\">running</span></div>"
        "<div class=\"svc\"><b>e1000 net</b><span class=\"%s\">%s</span></div>"
        "<div class=\"svc\"><b>httpd</b><span class=\"ok\">listening :80</span></div>"
        "<div class=\"sub\" style=\"margin-top:10px\">uptime <span id=\"up\">%s</span></div>"
        "</div>"
        "</div>",
        PAGE_HEAD, up,
        (unsigned)g_gfx.w, (unsigned)g_gfx.h,
        macbuf,
        (unsigned)net_rx_packets(), (unsigned)net_tx_packets(),
        (unsigned)net_http_requests(),
        (unsigned)(mem_usable_bytes() / (1024 * 1024)),
        (unsigned)((mem_usable_bytes() * 100) / (mem_total_bytes() ? mem_total_bytes() : 1)),
        (unsigned)(mem_total_bytes() / (1024 * 1024)),
        net_ready() ? "ok" : "warn", net_ready() ? "up" : "down",
        up);
    if (n > 0 && n < max) {
        int t = ksnprintf(out + n, (usize)(max - n), "%s", PAGE_TAIL);
        if (t > 0) n += t;
    }
    return n;
}

int http_build_response(const char *req, char *out, int outmax)
{
    char body[7000];
    /* path starts after the method and the first space */
    const char *p = req;
    while (*p && *p != ' ') p++;
    if (*p == ' ') p++;

    if (p[0] == '/' && p[1] == 'a' && p[2] == 'p' && p[3] == 'i') {
        int n = ksnprintf(body, sizeof(body),
            "{\"ok\":true,\"version\":\"0.3.0\",\"uptime\":\"%u d %02u:%02u:%02u\","
            "\"rx\":%u,\"tx\":%u,\"http\":%u,\"mem_mb\":%u,\"net\":\"%s\"}",
            (unsigned)(timer_ms() / 1000 / 86400),
            (unsigned)((timer_ms() / 1000 % 86400) / 3600),
            (unsigned)((timer_ms() / 1000 % 3600) / 60),
            (unsigned)(timer_ms() / 1000 % 60),
            (unsigned)net_rx_packets(), (unsigned)net_tx_packets(),
            (unsigned)net_http_requests(),
            (unsigned)(mem_usable_bytes() / (1024 * 1024)),
            net_ip_str());
        return ksnprintf(out, (usize)outmax,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Content-Length: %d\r\nConnection: close\r\n"
            "Server: RudyOS/0.3.0\r\nCache-Control: no-store\r\n\r\n%s",
            n, body);
    }

    if (p[0] == '/' && p[1] == 'f') { /* favicon */
        return ksnprintf(out, (usize)outmax,
            "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
    }

    int n = build_body(body, sizeof(body));
    if (n <= 0 || n >= (int)sizeof(body)) {
        const char *err = "HTTP/1.1 500 Internal Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        int m = (int)strlen(err);
        memcpy(out, err, (usize)m);
        return m;
    }
    return ksnprintf(out, (usize)outmax,
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
        "Content-Length: %d\r\nConnection: close\r\n"
        "Server: RudyOS/0.3.0\r\nCache-Control: no-store\r\n\r\n%s",
        n, body);
}
