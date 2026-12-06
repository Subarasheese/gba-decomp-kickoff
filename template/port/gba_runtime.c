#define _GNU_SOURCE
#include "gba_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

uint8_t *g_ewram = NULL;
uint8_t *g_iwram = NULL;
uint8_t *g_mmio  = NULL;
uint8_t *g_pal   = NULL;
uint8_t *g_vram  = NULL;
uint8_t *g_oam   = NULL;
uint8_t *g_rom   = NULL;
uint32_t g_rom_size = 0;

uint32_t g_gba_frame_sp = GBA_FRAME_BASE + GBA_FRAME_SIZE;

static uint8_t *g_frame_arena = NULL;
static uint16_t g_keyinput = 0x03FFu; /* active-low GBA KEYINPUT */
static int      g_in_vblank_irq = 0;
static int      g_in_vcount_irq = 0;
static uint16_t g_tm0_reload = 0u;
static uint32_t g_last_dma1_sad = 0u;
static uint32_t g_last_dma2_sad = 0u;
static uint32_t g_dma1_cur = 0u;
static uint32_t g_dma2_cur = 0u;
static uint16_t g_dma1_ctl_prev = 0u;
static uint16_t g_dma2_ctl_prev = 0u;

/* GBA EEPROM save memory (up to 8 KB, 6-bit and 14-bit addressing) */
#define GBA_EEPROM_SIZE 8192u
static uint8_t     g_eeprom[GBA_EEPROM_SIZE];
static uint32_t    g_eeprom_read_addr = 0u;
static const char *g_eeprom_path = "save.sav";

static void eeprom_load(void)
{
    memset(g_eeprom, 0xFF, sizeof(g_eeprom));
    FILE *f = fopen(g_eeprom_path, "rb");
    if (f) {
        size_t n = fread(g_eeprom, 1, sizeof(g_eeprom), f);
        (void)n;
        fclose(f);
    }
}

static void eeprom_save(void)
{
    FILE *f = fopen(g_eeprom_path, "wb");
    if (f) {
        fwrite(g_eeprom, 1, sizeof(g_eeprom), f);
        fclose(f);
    }
}

static void eeprom_dma_write(uint32_t src, uint32_t count)
{
    if (count < 9u) return;
    uint32_t b0 = gba_r16(src) & 1u;
    uint32_t b1 = gba_r16(src + 2u) & 1u;
    uint32_t op = (b0 << 1) | b1;
    if (op == 3u) {
        uint32_t addr_bits = (count >= 17u) ? 14u : 6u;
        uint32_t blk = 0u;
        for (uint32_t i = 0; i < addr_bits; i++) {
            blk = (blk << 1) | (gba_r16(src + (2u + i) * 2u) & 1u);
        }
        g_eeprom_read_addr = blk & 0x3FFu;
    } else if (op == 2u && count >= 73u) {
        uint32_t addr_bits = (count >= 81u) ? 14u : 6u;
        uint32_t blk = 0u;
        for (uint32_t i = 0; i < addr_bits; i++) {
            blk = (blk << 1) | (gba_r16(src + (2u + i) * 2u) & 1u);
        }
        uint32_t off = (blk & 0x3FFu) * 8u;
        for (uint32_t byte_i = 0; byte_i < 8u; byte_i++) {
            uint8_t val = 0u;
            for (uint32_t bit = 0; bit < 8u; bit++) {
                uint32_t idx = 2u + addr_bits + byte_i * 8u + bit;
                val = (uint8_t)((val << 1) | (gba_r16(src + idx * 2u) & 1u));
            }
            g_eeprom[off + byte_i] = val;
        }
        eeprom_save();
    }
}

static void eeprom_dma_read(uint32_t dst, uint32_t count)
{
    uint32_t off = (g_eeprom_read_addr & 0x3FFu) * 8u;
    for (uint32_t i = 0; i < count; i++) {
        uint16_t bit = 0u;
        if (i >= 4u && i < 68u) {
            uint32_t bi = i - 4u;
            bit = (uint16_t)((g_eeprom[off + (bi >> 3)] >> (7u - (bi & 7u))) & 1u);
        }
        gba_w16(dst + i * 2u, bit);
    }
}

static uint8_t *map_fixed(uint32_t addr, size_t size, int prot)
{
    size_t aligned = (size + 0xFFFu) & ~(size_t)0xFFFu;
    void *p = mmap((void *)(uintptr_t)addr, aligned, prot,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) {
        p = mmap((void *)(uintptr_t)addr, aligned, prot,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    }
    if (p == MAP_FAILED || (uintptr_t)p != (uintptr_t)addr) {
        fprintf(stderr, "[native-port] mmap failed for 0x%08X (size 0x%zX)\n", addr, aligned);
        return NULL;
    }
    return (uint8_t *)p;
}

void gba_set_keyinput(uint16_t mask_active_low)
{
    g_keyinput = mask_active_low & 0x03FFu;
    if (g_mmio) {
        g_mmio[0x130] = (uint8_t)(g_keyinput & 0xFFu);
        g_mmio[0x131] = (uint8_t)((g_keyinput >> 8) & 0xFFu);
    }
}

static uint8_t *resolve_ptr(uint32_t addr, uint32_t *avail, int for_write)
{
    uint32_t region = addr >> 24;
    uint32_t off = addr & 0x00FFFFFFu;
    switch (region) {
    case 0x02:
        off &= (GBA_EWRAM_SIZE - 1u);
        *avail = GBA_EWRAM_SIZE - off;
        return g_ewram + off;
    case 0x03:
        off &= (GBA_IWRAM_SIZE - 1u);
        *avail = GBA_IWRAM_SIZE - off;
        return g_iwram + off;
    case 0x04:
        if (off >= GBA_MMIO_SIZE) return NULL;
        *avail = GBA_MMIO_SIZE - off;
        return g_mmio + off;
    case 0x05:
        off &= (GBA_PAL_SIZE - 1u);
        *avail = GBA_PAL_SIZE - off;
        return g_pal + off;
    case 0x06:
        off &= 0x1FFFFu;
        if (off >= GBA_VRAM_SIZE) off -= 0x8000u;
        *avail = GBA_VRAM_SIZE - off;
        return g_vram + off;
    case 0x07:
        off &= (GBA_OAM_SIZE - 1u);
        *avail = GBA_OAM_SIZE - off;
        return g_oam + off;
    case 0x08: case 0x09: case 0x0A: case 0x0B: case 0x0C:
        if (for_write) return NULL;
        off = addr - (region >= 0x0Au ? (region >= 0x0Cu ? 0x0C000000u : 0x0A000000u) : 0x08000000u);
        if (off >= g_rom_size) return NULL;
        *avail = g_rom_size - off;
        return g_rom + off;
    case 0x0F:
        if (off >= GBA_FRAME_SIZE) return NULL;
        *avail = GBA_FRAME_SIZE - off;
        return g_frame_arena + off;
    default:
        return NULL;
    }
}

uint8_t gba_r8(uint32_t addr)
{
    uint32_t avail = 0;
    uint8_t *p = resolve_ptr(addr, &avail, 0);
    return (p && avail >= 1u) ? p[0] : 0u;
}

int8_t gba_rs8(uint32_t addr) { return (int8_t)gba_r8(addr); }

uint16_t gba_r16(uint32_t addr)
{
    if ((addr >> 24) == 0x0Du) return 1u; /* EEPROM ready */
    addr &= ~1u;
    uint32_t avail = 0;
    uint8_t *p = resolve_ptr(addr, &avail, 0);
    if (!p || avail < 2u) return 0u;
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

int16_t gba_rs16(uint32_t addr) { return (int16_t)gba_r16(addr); }

uint32_t gba_r32(uint32_t addr)
{
    uint32_t rot = (addr & 3u) * 8u;
    addr &= ~3u;
    uint32_t avail = 0;
    uint8_t *p = resolve_ptr(addr, &avail, 0);
    if (!p || avail < 4u) return 0u;
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
               | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return rot ? ((v >> rot) | (v << (32u - rot))) : v;
}

static void gba_dma_trigger(int ch)
{
    uint32_t base = 0xB0u + (uint32_t)ch * 12u;
    uint32_t sad = (uint32_t)g_mmio[base] | ((uint32_t)g_mmio[base + 1] << 8)
                 | ((uint32_t)g_mmio[base + 2] << 16) | ((uint32_t)g_mmio[base + 3] << 24);
    uint32_t dad = (uint32_t)g_mmio[base + 4] | ((uint32_t)g_mmio[base + 5] << 8)
                 | ((uint32_t)g_mmio[base + 6] << 16) | ((uint32_t)g_mmio[base + 7] << 24);
    uint16_t cnt = (uint16_t)(g_mmio[base + 8] | (g_mmio[base + 9] << 8));
    uint16_t ctl = (uint16_t)(g_mmio[base + 10] | (g_mmio[base + 11] << 8));

    if (!(ctl & 0x8000u)) return;
    if (((ctl >> 12) & 3u) != 0u) return;

    uint32_t count = cnt ? cnt : (ch == 3 ? 0x10000u : 0x4000u);
    int word32 = (ctl & 0x0400u) != 0;
    int step = word32 ? 4 : 2;
    uint32_t dst_mode = (ctl >> 5) & 3u;
    uint32_t src_mode = (ctl >> 7) & 3u;
    int32_t dst_inc = (dst_mode == 0 || dst_mode == 3) ? step : (dst_mode == 1 ? -step : 0);
    int32_t src_inc = (src_mode == 0) ? step : (src_mode == 1 ? -step : 0);

    uint32_t s = sad & ~(uint32_t)(step - 1);
    uint32_t d = dad & ~(uint32_t)(step - 1);
    if (ch == 3 && !word32 && (d >> 24) == 0x0Du) {
        eeprom_dma_write(s, count);
    } else if (ch == 3 && !word32 && (s >> 24) == 0x0Du) {
        eeprom_dma_read(d, count);
    } else {
        for (uint32_t i = 0; i < count; i++) {
            if (word32) gba_w32(d, gba_r32(s));
            else        gba_w16(d, gba_r16(s));
            s = (uint32_t)((int32_t)s + src_inc);
            d = (uint32_t)((int32_t)d + dst_inc);
        }
    }

    ctl &= (uint16_t)~0x8000u;
    g_mmio[base + 10] = (uint8_t)(ctl & 0xFFu);
    g_mmio[base + 11] = (uint8_t)(ctl >> 8);
}

static void gba_mmio_post_write(uint32_t off, uint32_t size)
{
    if (off <= 0x101u && off + size > 0x100u) {
        uint16_t v = (uint16_t)(g_mmio[0x100] | ((uint16_t)g_mmio[0x101] << 8));
        if (v != 0u) g_tm0_reload = v;
    }
    if (off <= 0xBFu && off + size > 0xBCu) {
        g_last_dma1_sad = (uint32_t)g_mmio[0xBC] | ((uint32_t)g_mmio[0xBD] << 8)
                        | ((uint32_t)g_mmio[0xBE] << 16) | ((uint32_t)g_mmio[0xBF] << 24);
        g_dma1_cur = g_last_dma1_sad;
    }
    if (off <= 0xCBu && off + size > 0xC8u) {
        g_last_dma2_sad = (uint32_t)g_mmio[0xC8] | ((uint32_t)g_mmio[0xC9] << 8)
                        | ((uint32_t)g_mmio[0xCA] << 16) | ((uint32_t)g_mmio[0xCB] << 24);
        g_dma2_cur = g_last_dma2_sad;
    }
    if (off <= 0xC7u && off + size > 0xC6u) {
        uint16_t ctl = (uint16_t)(g_mmio[0xC6] | ((uint16_t)g_mmio[0xC7] << 8));
        if ((ctl & 0x8000u) && !(g_dma1_ctl_prev & 0x8000u)) g_dma1_cur = g_last_dma1_sad;
        g_dma1_ctl_prev = ctl;
    }
    if (off <= 0xD3u && off + size > 0xD2u) {
        uint16_t ctl = (uint16_t)(g_mmio[0xD2] | ((uint16_t)g_mmio[0xD3] << 8));
        if ((ctl & 0x8000u) && !(g_dma2_ctl_prev & 0x8000u)) g_dma2_cur = g_last_dma2_sad;
        g_dma2_ctl_prev = ctl;
    }
    for (int ch = 0; ch < 4; ch++) {
        uint32_t ctl_off = 0xBAu + (uint32_t)ch * 12u;
        if (off <= ctl_off + 1u && off + size > ctl_off) gba_dma_trigger(ch);
    }
}

void gba_w8(uint32_t addr, uint8_t val)
{
    uint32_t region = addr >> 24;
    if (region == 0x05 || region == 0x06) {
        gba_w16(addr & ~1u, (uint16_t)val | ((uint16_t)val << 8));
        return;
    }
    if (region == 0x07) return;
    uint32_t avail = 0;
    uint8_t *p = resolve_ptr(addr, &avail, 1);
    if (!p || avail < 1u) return;
    p[0] = val;
    if (region == 0x04) gba_mmio_post_write(addr & 0x00FFFFFFu, 1u);
}

void gba_w16(uint32_t addr, uint16_t val)
{
    addr &= ~1u;
    uint32_t avail = 0;
    uint8_t *p = resolve_ptr(addr, &avail, 1);
    if (!p || avail < 2u) return;
    p[0] = (uint8_t)(val & 0xFFu);
    p[1] = (uint8_t)(val >> 8);
    if ((addr >> 24) == 0x04) gba_mmio_post_write(addr & 0x00FFFFFFu, 2u);
}

void gba_w32(uint32_t addr, uint32_t val)
{
    addr &= ~3u;
    uint32_t avail = 0;
    uint8_t *p = resolve_ptr(addr, &avail, 1);
    if (!p || avail < 4u) return;
    p[0] = (uint8_t)(val & 0xFFu);
    p[1] = (uint8_t)((val >> 8) & 0xFFu);
    p[2] = (uint8_t)((val >> 16) & 0xFFu);
    p[3] = (uint8_t)((val >> 24) & 0xFFu);
    if ((addr >> 24) == 0x04) gba_mmio_post_write(addr & 0x00FFFFFFu, 4u);
}

int gba_audio_sample_rate(void)
{
    if (g_tm0_reload == 0u) return 15768;
    int period = 65536 - (int)g_tm0_reload;
    if (period <= 0) return 15768;
    int rate = 16777216 / period;
    return (rate < 4000 || rate > 65536) ? 15768 : rate;
}

int gba_audio_get_frame(int16_t *stereo_s16_out, int max_frames)
{
    uint16_t soundcnt_x = gba_r16(0x04000084u);
    uint16_t soundcnt_h = gba_r16(0x04000082u);
    int rate = gba_audio_sample_rate();
    int frames = (int)((double)rate / 59.7275 + 0.5);
    if (frames > max_frames) frames = max_frames;
    if (frames <= 0) return 0;

    if (!(soundcnt_x & 0x0080u) || g_dma1_cur < 0x02000000u) {
        memset(stereo_s16_out, 0, (size_t)frames * 2u * sizeof(int16_t));
        return frames;
    }

    int stereo = (g_dma2_cur >= 0x02000000u) && ((soundcnt_h & 0x3000u) != 0u);
    uint32_t src_l = g_dma1_cur;
    uint32_t src_r = stereo ? g_dma2_cur : g_dma1_cur;
    int shift_a = (soundcnt_h & 0x0004u) ? 7 : 6;
    int shift_b = (soundcnt_h & 0x0008u) ? 7 : 6;

    for (int i = 0; i < frames; i++) {
        stereo_s16_out[i * 2 + 0] = (int16_t)((int32_t)gba_rs8(src_l + (uint32_t)i) << shift_a);
        stereo_s16_out[i * 2 + 1] = (int16_t)((int32_t)gba_rs8(src_r + (uint32_t)i) << shift_b);
    }
    g_dma1_cur += (uint32_t)frames;
    if (stereo) g_dma2_cur += (uint32_t)frames;
    return frames;
}

typedef uint32_t (*GbaFn4)(uint32_t, uint32_t, uint32_t, uint32_t);

uint32_t gba_call(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    uint32_t key = addr & ~1u;
    if (key == 0u) return 0u;

    uint32_t lo = 0u, hi = g_dispatch_count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t cur = g_dispatch_table[mid].addr;
        if (cur == key) {
            GbaFn4 fn = (GbaFn4)g_dispatch_table[mid].fn;
            return fn(r0, r1, r2, r3);
        }
        if (cur < key) lo = mid + 1u;
        else           hi = mid;
    }
    return gba_missing(key, r0, r1, r2, r3);
}

uint32_t gba_missing(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    (void)r0; (void)r1; (void)r2; (void)r3;
    static uint32_t logged[64];
    static int logged_count = 0;
    for (int i = 0; i < logged_count; i++) {
        if (logged[i] == addr) return 0u;
    }
    if (logged_count < 64) logged[logged_count++] = addr;
    fprintf(stderr, "[native-port] stubbed unlifted call 0x%08X (r0=0x%08X r1=0x%08X)\n", addr, r0, r1);
    return 0u;
}

void bios_soft_reset(void) { exit(0); }
void bios_stop(void) { platform_on_vblank(); }

void bios_vblank_wait(void)
{
    uint16_t ime = gba_r16(0x04000208u);
    uint16_t ie  = gba_r16(0x04000200u);
    if (!g_in_vcount_irq && (ime & 1u) && (ie & 0x0004u) && GBA_PORT_IRQ_TABLE_ADDR != 0u) {
        uint32_t fn = gba_r32(GBA_PORT_IRQ_TABLE_ADDR + 8u);
        if (fn >= 0x08000000u || (fn >= 0x03000000u && fn < 0x03008000u)) {
            g_in_vcount_irq = 1;
            gba_call(fn, 0, 0, 0, 0);
            g_in_vcount_irq = 0;
        }
    }
    if (!g_in_vblank_irq && (ime & 1u) && (ie & 1u) && GBA_PORT_IRQ_TABLE_ADDR != 0u) {
        uint32_t fn = gba_r32(GBA_PORT_IRQ_TABLE_ADDR + 0u);
        if (fn >= 0x08000000u || (fn >= 0x03000000u && fn < 0x03008000u)) {
            g_in_vblank_irq = 1;
            gba_call(fn, 0, 0, 0, 0);
            g_in_vblank_irq = 0;
        }
    }
    platform_on_vblank();
    if (platform_should_quit()) exit(0);
}

unsigned int bios_div(int num, int den)
{
    if (den == 0) return 0u;
    if (num == INT32_MIN && den == -1) return (unsigned int)INT32_MIN;
    return (unsigned int)(num / den);
}

unsigned int bios_sqrt(unsigned int val)
{
    uint32_t res = 0u, bit = 1u << 30;
    while (bit > val) bit >>= 2;
    while (bit != 0u) {
        if (val >= res + bit) { val -= res + bit; res = (res >> 1) + bit; }
        else res >>= 1;
        bit >>= 2;
    }
    return res;
}

unsigned int bios_cpu_set(unsigned int src, unsigned int dst, unsigned int control, unsigned int fast)
{
    uint32_t count = control & 0x1FFFFFu;
    int fill = (control & 0x01000000u) != 0;
    int word32 = fast || ((control & 0x04000000u) != 0);
    if (fast) count = (count + 7u) & ~7u;
    if (word32) {
        uint32_t s = src & ~3u, d = dst & ~3u, v = fill ? gba_r32(s) : 0u;
        for (uint32_t i = 0; i < count; i++) gba_w32(d + i * 4u, fill ? v : gba_r32(s + i * 4u));
    } else {
        uint32_t s = src & ~1u, d = dst & ~1u;
        uint16_t v = fill ? gba_r16(s) : 0u;
        for (uint32_t i = 0; i < count; i++) gba_w16(d + i * 2u, fill ? v : gba_r16(s + i * 2u));
    }
    return src;
}

void bios_bg_affine_set(unsigned int src, unsigned int dst, unsigned int count)
{
    for (uint32_t i = 0; i < count; i++) {
        int32_t orig_x = (int32_t)gba_r32(src + i * 20u + 0u);
        int32_t orig_y = (int32_t)gba_r32(src + i * 20u + 4u);
        int16_t disp_x = (int16_t)gba_r16(src + i * 20u + 8u);
        int16_t disp_y = (int16_t)gba_r16(src + i * 20u + 10u);
        int16_t sx     = (int16_t)gba_r16(src + i * 20u + 12u);
        int16_t sy     = (int16_t)gba_r16(src + i * 20u + 14u);
        uint16_t alpha = gba_r16(src + i * 20u + 16u);
        double rad = (double)(alpha >> 8) * (2.0 * 3.14159265358979323846 / 256.0);
        double c = cos(rad), s = sin(rad);
        int16_t pa = (int16_t)(c * sx), pb = (int16_t)(-s * sx);
        int16_t pc = (int16_t)(s * sy), pd = (int16_t)(c * sy);
        uint32_t d = dst + i * 16u;
        gba_w16(d + 0u, (uint16_t)pa);
        gba_w16(d + 2u, (uint16_t)pb);
        gba_w16(d + 4u, (uint16_t)pc);
        gba_w16(d + 6u, (uint16_t)pd);
        gba_w32(d + 8u, (uint32_t)(orig_x - (pa * disp_x + pb * disp_y)));
        gba_w32(d + 12u, (uint32_t)(orig_y - (pc * disp_x + pd * disp_y)));
    }
}

static void lz77_uncomp(uint32_t src, uint32_t dst, int vram16)
{
    uint32_t out_len = gba_r32(src) >> 8;
    uint32_t s = src + 4u, written = 0u;
    uint8_t *tmp = (uint8_t *)malloc(out_len + 4u);
    if (!tmp) return;
    while (written < out_len) {
        uint8_t flags = gba_r8(s++);
        for (int b = 7; b >= 0 && written < out_len; b--) {
            if (flags & (1u << b)) {
                uint8_t b0 = gba_r8(s++), b1 = gba_r8(s++);
                uint32_t len = ((uint32_t)(b0 >> 4)) + 3u;
                uint32_t disp = (((uint32_t)(b0 & 0x0Fu) << 8) | b1) + 1u;
                for (uint32_t k = 0; k < len && written < out_len; k++) {
                    tmp[written] = (disp <= written) ? tmp[written - disp] : 0u;
                    written++;
                }
            } else {
                tmp[written++] = gba_r8(s++);
            }
        }
    }
    if (vram16) {
        for (uint32_t i = 0; i + 1u < out_len; i += 2u)
            gba_w16(dst + i, (uint16_t)(tmp[i] | ((uint16_t)tmp[i + 1u] << 8)));
    } else {
        for (uint32_t i = 0; i < out_len; i++) gba_w8(dst + i, tmp[i]);
    }
    free(tmp);
}

void bios_lz77_wram(unsigned int src, unsigned int dst) { lz77_uncomp(src, dst, 0); }
void bios_lz77_vram(unsigned int src, unsigned int dst) { lz77_uncomp(src, dst, 1); }

static void rl_uncomp(uint32_t src, uint32_t dst, int vram16)
{
    uint32_t out_len = gba_r32(src) >> 8;
    uint32_t s = src + 4u, written = 0u;
    uint8_t *tmp = (uint8_t *)malloc(out_len + 4u);
    if (!tmp) return;
    while (written < out_len) {
        uint8_t flag = gba_r8(s++);
        if (flag & 0x80u) {
            uint32_t len = (flag & 0x7Fu) + 3u;
            uint8_t v = gba_r8(s++);
            for (uint32_t k = 0; k < len && written < out_len; k++) tmp[written++] = v;
        } else {
            uint32_t len = (flag & 0x7Fu) + 1u;
            for (uint32_t k = 0; k < len && written < out_len; k++) tmp[written++] = gba_r8(s++);
        }
    }
    if (vram16) {
        for (uint32_t i = 0; i + 1u < out_len; i += 2u)
            gba_w16(dst + i, (uint16_t)(tmp[i] | ((uint16_t)tmp[i + 1u] << 8)));
    } else {
        for (uint32_t i = 0; i < out_len; i++) gba_w8(dst + i, tmp[i]);
    }
    free(tmp);
}

void bios_rl_wram(unsigned int src, unsigned int dst) { rl_uncomp(src, dst, 0); }
void bios_rl_vram(unsigned int src, unsigned int dst) { rl_uncomp(src, dst, 1); }
void bios_huff_uncomp(unsigned int src, unsigned int dst) { (void)src; (void)dst; }
void bios_sound_bias(unsigned int level) { gba_w16(0x04000088u, level ? 0x0200u : 0x0000u); }

int gba_runtime_init(const char *rom_path)
{
    g_ewram       = map_fixed(GBA_EWRAM_BASE, GBA_EWRAM_SIZE, PROT_READ | PROT_WRITE);
    g_iwram       = map_fixed(GBA_IWRAM_BASE, GBA_IWRAM_SIZE, PROT_READ | PROT_WRITE);
    g_mmio        = map_fixed(GBA_MMIO_BASE,  GBA_MMIO_SIZE,  PROT_READ | PROT_WRITE);
    g_pal         = map_fixed(GBA_PAL_BASE,   GBA_PAL_SIZE,   PROT_READ | PROT_WRITE);
    g_vram        = map_fixed(GBA_VRAM_BASE,  GBA_VRAM_SIZE,  PROT_READ | PROT_WRITE);
    g_oam         = map_fixed(GBA_OAM_BASE,   GBA_OAM_SIZE,   PROT_READ | PROT_WRITE);
    g_frame_arena = map_fixed(GBA_FRAME_BASE, GBA_FRAME_SIZE, PROT_READ | PROT_WRITE);
    if (!g_ewram || !g_iwram || !g_mmio || !g_pal || !g_vram || !g_oam || !g_frame_arena) return -1;

    g_gba_frame_sp = GBA_FRAME_BASE + GBA_FRAME_SIZE;
    gba_set_keyinput(0x03FFu);
    g_mmio[0x006] = 160;

    FILE *f = fopen(rom_path, "rb");
    if (!f) { fprintf(stderr, "[native-port] Could not open ROM: %s\n", rom_path); return -1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (uint64_t)sz > GBA_ROM_MAX) { fclose(f); return -1; }
    g_rom = map_fixed(GBA_ROM_BASE, (size_t)sz, PROT_READ | PROT_WRITE);
    if (!g_rom) { fclose(f); return -1; }
    if (fread(g_rom, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return -1; }
    fclose(f);
    g_rom_size = (uint32_t)sz;
    mprotect(g_rom, ((size_t)sz + 0xFFFu) & ~(size_t)0xFFFu, PROT_READ);

    /* Apply startup ROM->RAM CRT0 copies from port_config.h */
    gba_port_apply_crt0_copies();
    eeprom_load();
    return 0;
}

void gba_runtime_shutdown(void) {}
