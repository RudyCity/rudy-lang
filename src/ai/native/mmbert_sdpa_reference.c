#include "rudy/ai/native/tokenizer_sdpa_reference.h"
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static int valid(size_t n, size_t m, size_t d, size_t dv, double scale) {
    return n && m && d && dv && n <= SIZE_MAX / m &&
      n <= SIZE_MAX / d && m <= SIZE_MAX / d && m <= SIZE_MAX / dv &&
      n <= SIZE_MAX / dv && isfinite(scale) && scale > 0.0;
}

static int probabilities(const double *q, const double *k, const double *mask,
                         size_t n, size_t m, size_t d, double scale, double *p) {
    for (size_t i = 0; i < n; ++i) {
        double maxv = -INFINITY;
        for (size_t j = 0; j < m; ++j) {
            double score = 0.0;
            for (size_t x = 0; x < d; ++x) {
                if (!isfinite(q[i*d+x]) || !isfinite(k[j*d+x])) return -1;
                score += q[i*d+x] * k[j*d+x];
            }
            score *= scale;
            if (mask) {
                double a = mask[i*m+j];
                if (!isfinite(a) && a != -INFINITY) return -1;
                score += a;
            }
            if (isnan(score) || score == INFINITY) return -1;
            p[i*m+j] = score;
            if (score > maxv) maxv = score;
        }
        if (maxv == -INFINITY) {
            memset(p + i*m, 0, m*sizeof(double));
            continue;
        }
        double sum = 0.0;
        for (size_t j = 0; j < m; ++j) {
            double x = p[i*m+j] == -INFINITY ? 0.0 : exp(p[i*m+j]-maxv);
            p[i*m+j] = x; sum += x;
        }
        if (!(sum > 0.0) || !isfinite(sum)) return -1;
        for (size_t j = 0; j < m; ++j) p[i*m+j] /= sum;
    }
    return 0;
}
int rudy_mmbert_sdpa_f64(const double *q, const double *k, const double *v,
    const double *mask, size_t n, size_t m, size_t d, size_t dv,
    double scale, double *out) {
    if (!q || !k || !v || !out || !valid(n,m,d,dv,scale) ||
        n*m > SIZE_MAX/sizeof(double)) return -1;
    double *p = malloc(n*m*sizeof(double));
    if (!p) return -1;
    int rc = probabilities(q,k,mask,n,m,d,scale,p);
    if (!rc) {
        for (size_t i=0; i<n; ++i) for (size_t z=0; z<dv; ++z) {
            double s=0.0;
            for (size_t j=0; j<m; ++j) {
                if (!isfinite(v[j*dv+z])) { rc=-1; break; }
                s+=p[i*m+j]*v[j*dv+z];
            }
            if (rc || !isfinite(s)) { rc=-1; break; }
            out[i*dv+z]=s;
        }
    }
    free(p);
    return rc;
}
int rudy_mmbert_sdpa_backward_f64(const double *q, const double *k,
    const double *v, const double *mask, const double *dout,
    size_t n, size_t m, size_t d, size_t dv, double scale,
    double *dq, double *dk, double *dv_grad) {
    if (!q || !k || !v || !dout || !dq || !dk || !dv_grad ||
        !valid(n,m,d,dv,scale) || n*m > SIZE_MAX/sizeof(double)) return -1;
    double *p = malloc(n*m*sizeof(double));
    double *dp = malloc(m*sizeof(double));
    if (!p || !dp) { free(p); free(dp); return -1; }
    int rc=probabilities(q,k,mask,n,m,d,scale,p);
    if (rc) goto done;
    /* All finite checks before applying any gradient. */
    for (size_t i=0;i<n*dv;++i) if (!isfinite(dout[i])) {rc=-1;goto done;}
    for (size_t i=0;i<m*dv;++i) if (!isfinite(v[i])) {rc=-1;goto done;}
    for (size_t i=0;i<n;++i) {
        double dot=0.0;
        for (size_t j=0;j<m;++j) {
            double s=0.0;
            for (size_t z=0;z<dv;++z) s+=dout[i*dv+z]*v[j*dv+z];
            dp[j]=s; dot+=s*p[i*m+j];
            for (size_t z=0;z<dv;++z)
                dv_grad[j*dv+z]+=p[i*m+j]*dout[i*dv+z];
        }
        for (size_t j=0;j<m;++j) {
            double ds=scale*p[i*m+j]*(dp[j]-dot);
            for (size_t x=0;x<d;++x) {
                dq[i*d+x]+=ds*k[j*d+x];
                dk[j*d+x]+=ds*q[i*d+x];
            }
        }
    }
done:
    free(p);free(dp);
    return rc;
}
