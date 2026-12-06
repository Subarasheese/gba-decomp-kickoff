#ifndef GBA_H
#define GBA_H

typedef unsigned char  u8;
typedef unsigned short u16;
typedef unsigned int   u32;
typedef signed char    s8;
typedef signed short   s16;
typedef signed int     s32;
typedef unsigned int   size_t;

#define REG_BASE 0x04000000
#define REG16(a) (*(volatile u16 *)((a) + REG_BASE))

#define IWRAM 0x03000000
#define EWRAM 0x02000000

#endif
