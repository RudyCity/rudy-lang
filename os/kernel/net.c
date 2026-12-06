/* Minimal IPv4/ARP/ICMP/TCP stack on top of the e1000 driver. */
#include "rudyos.h"

int e1000_init(void);
int e1000_send(const void *data, u32 len);
int e1000_receive(void *out, u32 max);
void e1000_get_mac(u8 out[6]);
int e1000_present(void);

#define IP4(a, b, c, d) ((u32)(a) | ((u32)(b) << 8) | ((u32)(c) << 16) | ((u32)(d) << 24))

#define OUR_IP   IP4(10, 0, 2, 15)
#define OUR_MASK IP4(255, 255, 255, 0)
#define OUR_GW   IP4(10, 0, 2, 2)
#define TCP_PORT 80

typedef struct {
    u8 dst[6];
    u8 src[6];
    u16 type;
} __attribute__((packed)) EthHdr;

typedef struct {
    u16 hwtype;
    u16 ptype;
    u8  hlen;
    u8  plen;
    u16 op;
    u8  sha[6];
    u32 spa;
    u8  tha[6];
    u32 tpa;
} __attribute__((packed)) ArpHdr;

typedef struct {
    u8  vihl;
    u8  tos;
    u16 len;
    u16 id;
    u16 frag;
    u8  ttl;
    u8  proto;
    u16 csum;
    u32 src;
    u32 dst;
} __attribute__((packed)) IpHdr;

typedef struct {
    u8  type;
    u8  code;
    u16 csum;
    u16 id;
    u16 seq;
} __attribute__((packed)) IcmpHdr;

typedef struct {
    u16 sport;
    u16 dport;
    u32 seq;
    u32 ack;
    u8  off;
    u8  flags;
    u16 win;
    u16 csum;
    u16 urg;
} __attribute__((packed)) TcpHdr;

#define ETH_ARP  0x0608
#define ETH_IP   0x0008

#define TCP_FIN 0x01
#define TCP_SYN 0x02
#define TCP_RST 0x04
#define TCP_PSH 0x08
#define TCP_ACK 0x10

static u8  g_mac[6];
static u8  g_bcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static int g_ready = 0;
static u64 g_rx = 0, g_tx = 0, g_http = 0;

static u8  g_txbuf[1600] __attribute__((aligned(16)));
static u8  g_rxbuf[2048] __attribute__((aligned(16)));

/* one TCP connection at a time is enough for the dashboard */
typedef struct {
    int state; /* 0 idle, 1 syn-rcvd, 2 established, 3 closing */
    u32 remote_ip;
    u16 remote_port;
    u32 our_seq;
    u32 their_seq;
    u8  remote_mac[6];
    u8  req[2048];
    int req_len;
    u8  resp[8192];
    int resp_len;
    int resp_sent;
} TcpConn;

static TcpConn g_tcp;

static u16 csum16(const void *data, u32 len)
{
    const u8 *p = (const u8 *)data;
    u32 sum = 0;
    while (len > 1) {
        sum += (u32)p[0] | ((u32)p[1] << 8);
        p += 2;
        len -= 2;
    }
    if (len) sum += (u32)p[0];
    while (sum >> 16) sum = (sum & 0xFFFF) + (sum >> 16);
    return (u16)~sum;
}

static void put_be32(u8 *p, u32 v)
{
    p[0] = (u8)(v >> 24); p[1] = (u8)(v >> 16); p[2] = (u8)(v >> 8); p[3] = (u8)v;
}

static u32 get_be32(const u8 *p)
{
    return ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | (u32)p[3];
}

static int eth_send(const u8 *dst, u16 type, const void *payload, u32 len)
{
    EthHdr *e = (EthHdr *)g_txbuf;
    memcpy(e->dst, dst, 6);
    memcpy(e->src, g_mac, 6);
    e->type = type;
    if (len > sizeof(g_txbuf) - sizeof(EthHdr)) return -1;
    memcpy(g_txbuf + sizeof(EthHdr), payload, len);
    if (e1000_send(g_txbuf, (u32)sizeof(EthHdr) + len) != 0) return -1;
    g_tx++;
    return 0;
}

static void arp_send(u16 op, const u8 *dst_mac, u32 target_ip)
{
    ArpHdr a;
    a.hwtype = 0x0100;      /* 1 */
    a.ptype = 0x0008;       /* 0x0800 */
    a.hlen = 6; a.plen = 4; a.op = (u16)((op >> 8) | (op << 8));
    memcpy(a.sha, g_mac, 6);
    a.spa = OUR_IP;
    memcpy(a.tha, dst_mac, 6);
    a.tpa = target_ip;
    eth_send(dst_mac, 0x0608, &a, sizeof(a));
}

static void tcp_send_segment(TcpConn *c, u8 flags, const u8 *data, u32 len)
{
    u8 pkt[1600];
    IpHdr *ip = (IpHdr *)pkt;
    TcpHdr *tcp = (TcpHdr *)(pkt + sizeof(IpHdr));
    u8 *payload = pkt + sizeof(IpHdr) + sizeof(TcpHdr);
    u32 total = (u32)sizeof(IpHdr) + (u32)sizeof(TcpHdr) + len;

    memset(ip, 0, sizeof(IpHdr));
    ip->vihl = 0x45;
    ip->len = (u16)((total >> 8) | (total << 8));
    ip->id = 0;
    ip->frag = 0;
    ip->ttl = 64;
    ip->proto = 6;
    ip->src = OUR_IP;
    ip->dst = c->remote_ip;
    ip->csum = 0;

    memset(tcp, 0, sizeof(TcpHdr));
    tcp->sport = (u16)((TCP_PORT >> 8) | (TCP_PORT << 8));
    tcp->dport = (u16)((c->remote_port >> 8) | (c->remote_port << 8));
    put_be32((u8 *)&tcp->seq, c->our_seq);
    put_be32((u8 *)&tcp->ack, c->their_seq);
    tcp->off = 5 << 4;
    tcp->flags = flags;
    tcp->win = 0x2000;

    if (len) memcpy(payload, data, len);

    /* IP checksum */
    ip->csum = csum16(ip, sizeof(IpHdr));

    /* TCP checksum with pseudo header */
    {
        u8 pseudo[12];
        pseudo[0] = (u8)(OUR_IP); pseudo[1] = (u8)(OUR_IP >> 8);
        pseudo[2] = (u8)(OUR_IP >> 16); pseudo[3] = (u8)(OUR_IP >> 24);
        pseudo[4] = (u8)(c->remote_ip); pseudo[5] = (u8)(c->remote_ip >> 8);
        pseudo[6] = (u8)(c->remote_ip >> 16); pseudo[7] = (u8)(c->remote_ip >> 24);
        pseudo[8] = 0; pseudo[9] = 6;
        pseudo[10] = (u8)((u32)(sizeof(TcpHdr) + len) >> 8);
        pseudo[11] = (u8)(sizeof(TcpHdr) + len);
        u32 sum = 0;
        const u8 *p;
        u32 i;
        for (p = pseudo, i = 0; i < 12; i += 2) sum += (u32)p[i] | ((u32)p[i + 1] << 8);
        for (p = (const u8 *)tcp, i = 0; i + 1 < (u32)sizeof(TcpHdr) + len; i += 2)
            sum += (u32)p[i] | ((u32)p[i + 1] << 8);
        if (((u32)sizeof(TcpHdr) + len) & 1)
            sum += (u32)((const u8 *)tcp)[(sizeof(TcpHdr) + len) - 1];
        while (sum >> 16) sum = (sum & 0xFFFF) + (sum >> 16);
        tcp->csum = (u16)~sum;
    }

    eth_send(c->remote_mac, ETH_IP, pkt, total);
    c->our_seq += len;
    if (flags & (TCP_SYN | TCP_FIN)) c->our_seq += 1;
}

static void http_handle_tcp(TcpConn *c)
{
    if (c->state != 2) return;
    if (c->req_len <= 0) return;

    kprintf("httpd: served %s request\n",
            (c->req[0] == 'G' && c->req[1] == 'E' && c->req[2] == 'T') ? "GET" : "other");
    int method_ok = (c->req[0] == 'G' && c->req[1] == 'E' && c->req[2] == 'T');
    if (!method_ok) {
        static const char *bad = "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        tcp_send_segment(c, TCP_ACK | TCP_PSH | TCP_FIN, (const u8 *)bad, (u32)strlen(bad));
        c->state = 3;
        return;
    }

    extern int http_build_response(const char *req, char *out, int outmax);
    int n = http_build_response((const char *)c->req, c->resp, (int)sizeof(c->resp));
    if (n <= 0) {
        n = ksnprintf((char *)c->resp, sizeof(c->resp),
                      "HTTP/1.1 500 Internal Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    }
    g_http++;

    u32 off = 0;
    while (off < (u32)n) {
        u32 chunk = (u32)n - off;
        if (chunk > 1100) chunk = 1100;
        tcp_send_segment(c, TCP_ACK | TCP_PSH, c->resp + off, chunk);
        off += chunk;
    }
    tcp_send_segment(c, TCP_ACK | TCP_FIN, NULL, 0);
    c->state = 3;
}

static void ip_handle(const u8 *pkt, u32 len)
{
    if (len < sizeof(IpHdr)) return;
    const IpHdr *ip = (const IpHdr *)pkt;
    u32 ihl = (u32)(ip->vihl & 0x0F) * 4u;
    if (ihl < sizeof(IpHdr) || ihl > len) return;
    if (ip->dst != OUR_IP) return;

    /* trust the IP total length, not the padded Ethernet frame length */
    u32 ip_total = (u32)(((ip->len >> 8) | (ip->len << 8)) & 0xFFFFu);
    if (ip_total < ihl || ip_total > len) ip_total = len;

    if (ip->proto == 1 && ip_total >= ihl + 8) {
        const IcmpHdr *ic = (const IcmpHdr *)(pkt + ihl);
        if (ic->type == 8) { /* echo request */
            u8 reply[1600];
            u32 icmp_len = ip_total - ihl;
            if (icmp_len > sizeof(reply)) return;
            memcpy(reply, ic, icmp_len);
            ((IcmpHdr *)reply)->type = 0;
            ((IcmpHdr *)reply)->csum = 0;
            ((IcmpHdr *)reply)->csum = csum16(reply, icmp_len);
            /* reply to the sender's MAC */
            const EthHdr *eth = (const EthHdr *)(pkt - sizeof(EthHdr));
            eth_send(eth->src, ETH_IP, reply, icmp_len);
        }
        return;
    }

    if (ip->proto == 6 && ip_total >= ihl + sizeof(TcpHdr)) {
        const TcpHdr *tcp = (const TcpHdr *)(pkt + ihl);
        u16 sport = (u16)((tcp->sport >> 8) | (tcp->sport << 8));
        u32 tcp_off = (u32)(tcp->off >> 4) * 4u;
        u32 payload_len = (ip_total > ihl + tcp_off) ? ip_total - ihl - tcp_off : 0;
        const u8 *payload = pkt + ihl + tcp_off;


        if ((tcp->flags & TCP_SYN) && !(tcp->flags & TCP_ACK)) {
            const EthHdr *eth = (const EthHdr *)(pkt - sizeof(EthHdr));
            g_tcp.state = 1;
            g_tcp.remote_ip = ip->src;
            g_tcp.remote_port = sport;
            g_tcp.our_seq = 0x12340000u;
            g_tcp.their_seq = get_be32((const u8 *)&tcp->seq) + 1;
            g_tcp.req_len = 0;
            g_tcp.resp_len = 0;
            g_tcp.resp_sent = 0;
            memcpy(g_tcp.remote_mac, eth->src, 6);
            tcp_send_segment(&g_tcp, TCP_SYN | TCP_ACK, NULL, 0);
            return;
        }

        if (g_tcp.state == 0) return;
        if (ip->src != g_tcp.remote_ip || sport != g_tcp.remote_port) return;

        if (g_tcp.state == 1 && (tcp->flags & TCP_ACK)) {
            g_tcp.state = 2;
        }

        if (payload_len > 0 && g_tcp.state == 2) {
            if (g_tcp.req_len + (int)payload_len < (int)sizeof(g_tcp.req)) {
                memcpy(g_tcp.req + g_tcp.req_len, payload, payload_len);
                g_tcp.req_len += (int)payload_len;
                g_tcp.req[g_tcp.req_len] = 0;
            }
            g_tcp.their_seq = get_be32((const u8 *)&tcp->seq) + payload_len;
            tcp_send_segment(&g_tcp, TCP_ACK, NULL, 0);
            /* wait for the full request headers */
            if (g_tcp.req_len >= 4) {
                int complete = 0;
                for (int i = 0; i + 3 < g_tcp.req_len; i++) {
                    if (g_tcp.req[i] == '\r' && g_tcp.req[i + 1] == '\n' &&
                        g_tcp.req[i + 2] == '\r' && g_tcp.req[i + 3] == '\n') {
                        complete = 1;
                        break;
                    }
                }
                if (complete) http_handle_tcp(&g_tcp);
            }
            return;
        }

        if (tcp->flags & TCP_FIN) {
            g_tcp.their_seq++;
            tcp_send_segment(&g_tcp, TCP_ACK, NULL, 0);
            g_tcp.state = 0;
            return;
        }
    }
}

static void eth_handle(const u8 *pkt, u32 len)
{
    if (len < sizeof(EthHdr)) return;
    const EthHdr *eth = (const EthHdr *)pkt;
    const u8 *payload = pkt + sizeof(EthHdr);
    u32 plen = len - sizeof(EthHdr);

    if (eth->type == ETH_ARP && plen >= sizeof(ArpHdr)) {
        const ArpHdr *a = (const ArpHdr *)payload;
        u16 op = (u16)((a->op >> 8) | (a->op << 8));
        if (op == 1 && a->tpa == OUR_IP) {
            arp_send(2, a->sha, a->spa);
        }
        return;
    }

    if (eth->type == ETH_IP && plen >= sizeof(IpHdr)) {
        /* ip_handle expects a pointer to the IP header; eth_send needs the
         * original frame's source MAC, recover it from the frame start. */
        ip_handle(payload, plen);
    }
}

void net_init(void)
{
    if (!e1000_init()) {
        g_ready = 0;
        return;
    }
    e1000_get_mac(g_mac);
    g_ready = 1;
    arp_send(2, g_bcast, OUR_GW);
}

void net_poll(void)
{
    if (!g_ready) return;
    for (;;) {
        int n = e1000_receive(g_rxbuf, sizeof(g_rxbuf));
        if (n <= 0) break;
        g_rx++;
        eth_handle(g_rxbuf, (u32)n);
    }
}

int net_ready(void) { return g_ready; }

const char *net_ip_str(void)
{
    static char buf[20];
    ksnprintf(buf, sizeof(buf), "10.0.2.15");
    return buf;
}

u64 net_rx_packets(void) { return g_rx; }
u64 net_tx_packets(void) { return g_tx; }
u64 net_http_requests(void) { return g_http; }

void net_mac_str(char *out)
{
    ksnprintf(out, 18, "%02x:%02x:%02x:%02x:%02x:%02x",
              g_mac[0], g_mac[1], g_mac[2], g_mac[3], g_mac[4], g_mac[5]);
}
