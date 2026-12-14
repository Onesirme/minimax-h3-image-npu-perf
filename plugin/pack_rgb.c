#include <stdint.h>
#include <string.h>
#include <arpa/inet.h>
#include <zlib.h>

typedef unsigned char byte;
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
void pack_rgb(const byte *src, unsigned w, unsigned h, char *out) {
    byte buf[65632]="\211PNG\r\n\032\n";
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
        size_t aligned=used-used%3;
        emit(&out,buf,aligned);
        used-=aligned; memmove(buf,buf+aligned,used);
    }
    put(buf+used,ad); put(buf+used+4,crc32(crc,buf+used,4));
    put(buf+used+8,0); memcpy(buf+used+12,"IEND",4);
    put(buf+used+16,crc32(0,buf+used+12,4));
    emit(&out,buf,used+20);
}
