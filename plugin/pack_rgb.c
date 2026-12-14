#include <stdint.h>
#include <string.h>
#include <arpa/inet.h>
#include <dlfcn.h>

typedef unsigned char byte;
typedef uint32_t (*deflate_fn)(uint32_t, const byte *, size_t);
typedef unsigned long (*z_fn)(unsigned long, const byte *, unsigned);
static deflate_fn fast_crc, fast_adler;
static z_fn z_crc, z_adler;

__attribute__((constructor)) static void init_checksums(void) {
    void *lib = dlopen("libdeflate.so.0", RTLD_LOCAL | RTLD_LAZY);
    if (lib) {
        fast_crc = (deflate_fn)dlsym(lib, "libdeflate_crc32");
        fast_adler = (deflate_fn)dlsym(lib, "libdeflate_adler32");
        if (fast_crc && fast_adler) return;
    }
    lib = dlopen("libz.so.1", RTLD_LOCAL | RTLD_LAZY);
    if (lib) {
        z_crc = (z_fn)dlsym(lib, "crc32");
        z_adler = (z_fn)dlsym(lib, "adler32");
    }
}

int png_ready(void) {
    return (fast_crc && fast_adler) || (z_crc && z_adler);
}

static uint32_t crc32(uint32_t crc, const byte *p, unsigned n) {
    return fast_crc ? fast_crc(crc,p,n) : (uint32_t)z_crc(crc,p,n);
}

static uint32_t adler32(uint32_t ad, const byte *p, unsigned n) {
    return fast_adler ? fast_adler(ad,p,n) : (uint32_t)z_adler(ad,p,n);
}

static const char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static void emit(char **out, const byte *p, size_t n) {
    char *q=*out;
    while(n>=3) {
        unsigned v=(p[0]<<16)|(p[1]<<8)|p[2];
        *q++=alphabet[v>>18]; *q++=alphabet[(v>>12)&63];
        *q++=alphabet[(v>>6)&63]; *q++=alphabet[v&63];
        p+=3; n-=3;
    }
    if(n) {
        *q++=alphabet[p[0]>>2];
        *q++=alphabet[((p[0]&3)<<4)|(n==2?p[1]>>4:0)];
        *q++=n==2?alphabet[(p[1]&15)<<2]:'=';
        *q++='=';
    }
    *out=q;
}
static void put(byte *p, uint32_t v) {
    v=htonl(v);
    memcpy(p,&v,4);
}
void encode_b64(const byte *p, size_t n, char *out);

static inline void write_png(const byte *src, unsigned w, unsigned h, byte *buf, char *out) {
    memcpy(buf,"\211PNG\r\n\032\n",8);
    memset(buf+26,0,3);
    size_t row=3UL*w+1, left=row*h, x=0;
    put(buf+8,13); memcpy(buf+12,"IHDR",4);
    put(buf+16,w); put(buf+20,h); buf[24]=8; buf[25]=2;
    put(buf+29,crc32(0,buf+12,17));
    put(buf+33,left+5*((left+65534)/65535)+6);
    memcpy(buf+37,"IDAT\170\001",6);
    uint32_t crc=crc32(0,buf+37,6), ad=1;
    size_t used=43;
    while(left) {
        unsigned n=left>65535?65535:left;
        byte *b=buf+used;
        b[0]=left==n; b[1]=n; b[2]=n>>8;
        b[3]=~b[1]; b[4]=~b[2];
        size_t i=0;
        while(i<n) {
            if(!x) { b[5+i++]=0; x++; }
            size_t k=row-x<n-i?row-x:n-i;
            memcpy(b+5+i,src,k); src+=k; i+=k; x+=k;
            if(x==row) x=0;
        }
        ad=adler32(ad,b+5,n); crc=crc32(crc,b,n+5);
        used+=5+n; left-=n;
        if (!out) continue;
        size_t aligned=used-used%3;
        encode_b64(buf,aligned,out);
        out+=4*(aligned/3);
        used-=aligned; memmove(buf,buf+aligned,used);
    }
    put(buf+used,ad); put(buf+used+4,crc32(crc,buf+used,4));
    put(buf+used+8,0); memcpy(buf+used+12,"IEND",4);
    put(buf+used+16,crc32(0,buf+used+12,4));
    if (out) encode_b64(buf,used+20,out);
}


void pack_rgb(const byte *src, unsigned w, unsigned h, char *out) {
    _Alignas(64) byte buf[65632];
    write_png(src,w,h,buf,out);
}

void pack_png_stored(const byte *src, unsigned w, unsigned h, byte *dst) {
    write_png(src,w,h,dst,NULL);
}

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Encode into caller-owned storage. write_png feeds complete triples except
 * for the final tail, so both the stored and fused paths use identical bytes. */
void encode_b64(const byte *p, size_t n, char *out) {
#if defined(__aarch64__)
    const uint8x16x4_t table = vld1q_u8_x4((const byte *)alphabet);
    while (n >= 48) {
        uint8x16x3_t x = vld3q_u8(p);
        uint8x16x4_t y;
        y.val[0] = vqtbl4q_u8(table, vshrq_n_u8(x.val[0], 2));
        y.val[1] = vqtbl4q_u8(table, vsliq_n_u8(vshrq_n_u8(x.val[1], 4),
                                                vandq_u8(x.val[0], vdupq_n_u8(3)), 4));
        y.val[2] = vqtbl4q_u8(table, vsliq_n_u8(vshrq_n_u8(x.val[2], 6),
                                                vandq_u8(x.val[1], vdupq_n_u8(15)), 2));
        y.val[3] = vqtbl4q_u8(table, vandq_u8(x.val[2], vdupq_n_u8(63)));
        vst4q_u8((byte *)out, y);
        p += 48;
        out += 64;
        n -= 48;
    }
#endif
    emit(&out, p, n);
}
