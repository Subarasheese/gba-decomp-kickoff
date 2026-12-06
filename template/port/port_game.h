#ifndef PORT_GAME_H
#define PORT_GAME_H

/* Included by every generated native game translation unit (port/gen). */

#include <stdint.h>

typedef struct GbaDispatchEntry {
    uint32_t addr;
    void (*fn)(void);
} GbaDispatchEntry;

extern const GbaDispatchEntry g_dispatch_table[];
extern const unsigned int g_dispatch_count;

/* Memory accesses go through the platform layer for GBA bus & MMIO semantics. */
uint8_t  gba_r8(uint32_t addr);
int8_t   gba_rs8(uint32_t addr);
uint16_t gba_r16(uint32_t addr);
int16_t  gba_rs16(uint32_t addr);
uint32_t gba_r32(uint32_t addr);
void gba_w8(uint32_t addr, uint8_t val);
void gba_w16(uint32_t addr, uint16_t val);
void gba_w32(uint32_t addr, uint32_t val);

/* Indirect calls through GBA code addresses (vtables, callbacks, IRQs). */
uint32_t gba_call(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3);
uint32_t gba_missing(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3);

/* Addressed local stack frames live in a low-memory arena (32-bit pointers). */
extern uint32_t g_gba_frame_sp;
static inline void gba_frame_release(uint32_t *saved) { g_gba_frame_sp = *saved; }
#define GBA_FRAME(name, words) \
    __attribute__((cleanup(gba_frame_release))) uint32_t name##_saved_sp = g_gba_frame_sp; \
    volatile unsigned int *name = (volatile unsigned int *)(uintptr_t)(g_gba_frame_sp -= (((words) * 4u) + 7u) & ~7u)

/* Native implementations of the GBA BIOS services the game uses. */
void     bios_soft_reset(void);
void     bios_stop(void);
void     bios_vblank_wait(void);
unsigned int bios_div(int num, int den);
unsigned int bios_sqrt(unsigned int val);
unsigned int bios_cpu_set(unsigned int src, unsigned int dst, unsigned int control, unsigned int fast);
void     bios_bg_affine_set(unsigned int src, unsigned int dst, unsigned int count);
void     bios_lz77_wram(unsigned int src, unsigned int dst);
void     bios_lz77_vram(unsigned int src, unsigned int dst);
void     bios_huff_uncomp(unsigned int src, unsigned int dst);
void     bios_rl_wram(unsigned int src, unsigned int dst);
void     bios_rl_vram(unsigned int src, unsigned int dst);
void     bios_sound_bias(unsigned int level);

#endif
