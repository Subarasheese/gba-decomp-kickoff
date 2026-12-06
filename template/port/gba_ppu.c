#include "gba_runtime.h"
#include <string.h>

static inline uint32_t bgr555_to_rgba(uint16_t c)
{
    uint32_t r = (c & 31u) * 255u / 31u;
    uint32_t g = ((c >> 5) & 31u) * 255u / 31u;
    uint32_t b = ((c >> 10) & 31u) * 255u / 31u;
    return r | (g << 8) | (b << 16) | 0xFF000000u;
}

static inline uint16_t pal_bg(uint32_t idx)
{
    idx &= 255u;
    return (uint16_t)(g_pal[idx * 2u] | ((uint16_t)g_pal[idx * 2u + 1u] << 8));
}

static inline uint16_t pal_obj(uint32_t idx)
{
    idx &= 255u;
    return (uint16_t)(g_pal[512u + idx * 2u] | ((uint16_t)g_pal[512u + idx * 2u + 1u] << 8));
}

static inline uint16_t mmio16(uint32_t off)
{
    return (uint16_t)(g_mmio[off] | ((uint16_t)g_mmio[off + 1u] << 8));
}

static inline int32_t mmio28_signed(uint32_t off)
{
    uint32_t v = (uint32_t)g_mmio[off] | ((uint32_t)g_mmio[off + 1u] << 8)
               | ((uint32_t)g_mmio[off + 2u] << 16) | ((uint32_t)g_mmio[off + 3u] << 24);
    if (v & 0x08000000u) v |= 0xF0000000u;
    return (int32_t)v;
}

static void render_regular_bg(int bg, uint16_t *line_color, uint8_t *line_prio, uint8_t *line_layer)
{
    uint16_t cnt = mmio16(0x08u + (uint32_t)bg * 2u);
    uint8_t prio = (uint8_t)(cnt & 3u);
    uint32_t char_base = ((uint32_t)((cnt >> 2) & 3u)) * 0x4000u;
    int is_8bpp = (cnt & 0x0080u) != 0;
    uint32_t map_base = ((uint32_t)((cnt >> 8) & 31u)) * 0x0800u;
    uint32_t size = (cnt >> 14) & 3u;
    uint32_t map_w = (size == 1u || size == 3u) ? 512u : 256u;
    uint32_t map_h = (size == 2u || size == 3u) ? 512u : 256u;
    uint32_t hofs = mmio16(0x10u + (uint32_t)bg * 4u) & 511u;
    uint32_t vofs = mmio16(0x12u + (uint32_t)bg * 4u) & 511u;

    for (uint32_t sy = 0; sy < GBA_SCREEN_H; sy++) {
        uint32_t wy = (sy + vofs) & (map_h - 1u);
        uint32_t ty = wy >> 3;
        uint32_t py = wy & 7u;
        for (uint32_t sx = 0; sx < GBA_SCREEN_W; sx++) {
            uint32_t idx = sy * GBA_SCREEN_W + sx;
            if (prio > line_prio[idx]) continue;
            if (prio == line_prio[idx] && (uint8_t)bg >= line_layer[idx]) continue;

            uint32_t wx = (sx + hofs) & (map_w - 1u);
            uint32_t tx = wx >> 3;
            uint32_t px = wx & 7u;

            uint32_t sbb = 0u;
            if (tx >= 32u) sbb += 1u;
            if (ty >= 32u) sbb += (map_w == 512u) ? 2u : 1u;
            uint32_t entry_off = map_base + sbb * 0x0800u + (((ty & 31u) * 32u + (tx & 31u)) * 2u);
            if (entry_off + 1u >= GBA_VRAM_SIZE) continue;
            uint16_t entry = (uint16_t)(g_vram[entry_off] | ((uint16_t)g_vram[entry_off + 1u] << 8));
            uint32_t tile = entry & 0x03FFu;
            uint32_t fx = (entry & 0x0400u) ? (7u - px) : px;
            uint32_t fy = (entry & 0x0800u) ? (7u - py) : py;

            uint32_t pal_idx = 0u;
            if (is_8bpp) {
                uint32_t toff = char_base + tile * 64u + fy * 8u + fx;
                if (toff < GBA_VRAM_SIZE) pal_idx = g_vram[toff];
            } else {
                uint32_t toff = char_base + tile * 32u + fy * 4u + (fx >> 1);
                if (toff < GBA_VRAM_SIZE) {
                    uint8_t b = g_vram[toff];
                    uint32_t nib = (fx & 1u) ? (b >> 4) : (b & 0x0Fu);
                    if (nib) pal_idx = ((entry >> 12) & 0x0Fu) * 16u + nib;
                }
            }
            if (pal_idx != 0u) {
                line_color[idx] = pal_bg(pal_idx);
                line_prio[idx] = prio;
                line_layer[idx] = (uint8_t)bg;
            }
        }
    }
}

static void render_affine_bg(int bg, uint16_t *line_color, uint8_t *line_prio, uint8_t *line_layer)
{
    uint16_t cnt = mmio16(0x08u + (uint32_t)bg * 2u);
    uint8_t prio = (uint8_t)(cnt & 3u);
    uint32_t char_base = ((uint32_t)((cnt >> 2) & 3u)) * 0x4000u;
    uint32_t map_base = ((uint32_t)((cnt >> 8) & 31u)) * 0x0800u;
    int wrap = (cnt & 0x2000u) != 0;
    uint32_t dim = 128u << ((cnt >> 14) & 3u);
    uint32_t tiles_per_row = dim >> 3;

    uint32_t pbase = (bg == 2) ? 0x20u : 0x30u;
    int16_t pa = (int16_t)mmio16(pbase + 0u);
    int16_t pb = (int16_t)mmio16(pbase + 2u);
    int16_t pc = (int16_t)mmio16(pbase + 4u);
    int16_t pd = (int16_t)mmio16(pbase + 6u);
    int32_t ref_x = mmio28_signed(pbase + 8u);
    int32_t ref_y = mmio28_signed(pbase + 12u);

    for (uint32_t sy = 0; sy < GBA_SCREEN_H; sy++) {
        int32_t cx = ref_x + pb * (int32_t)sy;
        int32_t cy = ref_y + pd * (int32_t)sy;
        for (uint32_t sx = 0; sx < GBA_SCREEN_W; sx++, cx += pa, cy += pc) {
            uint32_t idx = sy * GBA_SCREEN_W + sx;
            if (prio > line_prio[idx]) continue;
            if (prio == line_prio[idx] && (uint8_t)bg >= line_layer[idx]) continue;

            int32_t tx_px = cx >> 8;
            int32_t ty_px = cy >> 8;
            if (wrap) {
                tx_px &= (int32_t)(dim - 1u);
                ty_px &= (int32_t)(dim - 1u);
            } else if (tx_px < 0 || ty_px < 0 || (uint32_t)tx_px >= dim || (uint32_t)ty_px >= dim) {
                continue;
            }
            uint32_t moff = map_base + ((uint32_t)ty_px >> 3) * tiles_per_row + ((uint32_t)tx_px >> 3);
            if (moff >= GBA_VRAM_SIZE) continue;
            uint32_t tile = g_vram[moff];
            uint32_t toff = char_base + tile * 64u + ((uint32_t)ty_px & 7u) * 8u + ((uint32_t)tx_px & 7u);
            if (toff >= GBA_VRAM_SIZE) continue;
            uint8_t pal_idx = g_vram[toff];
            if (pal_idx != 0u) {
                line_color[idx] = pal_bg(pal_idx);
                line_prio[idx] = prio;
                line_layer[idx] = (uint8_t)bg;
            }
        }
    }
}

static void render_sprites(uint16_t dispcnt, uint16_t *line_color, uint8_t *line_prio, uint8_t *line_layer)
{
    static const uint8_t obj_w[3][4] = {{8, 16, 32, 64}, {16, 32, 32, 64}, {8, 8, 16, 32}};
    static const uint8_t obj_h[3][4] = {{8, 16, 32, 64}, {8, 8, 16, 32}, {16, 32, 32, 64}};
    int mapping_1d = (dispcnt & 0x0040u) != 0;

    for (int i = 127; i >= 0; i--) {
        uint32_t off = (uint32_t)i * 8u;
        uint16_t a0 = (uint16_t)(g_oam[off] | ((uint16_t)g_oam[off + 1u] << 8));
        uint16_t a1 = (uint16_t)(g_oam[off + 2u] | ((uint16_t)g_oam[off + 3u] << 8));
        uint16_t a2 = (uint16_t)(g_oam[off + 4u] | ((uint16_t)g_oam[off + 5u] << 8));

        uint32_t mode = (a0 >> 8) & 3u;
        if (mode == 2u) continue; /* disabled */
        uint32_t shape = (a0 >> 14) & 3u;
        if (shape == 3u) continue;
        uint32_t size = (a1 >> 14) & 3u;
        int w = obj_w[shape][size];
        int h = obj_h[shape][size];
        int is_affine = (mode == 1u || mode == 3u);
        int bw = (mode == 3u) ? w * 2 : w;
        int bh = (mode == 3u) ? h * 2 : h;

        int oy = (int)(a0 & 0xFFu);
        if (oy >= 160) oy -= 256;
        int ox = (int)(a1 & 0x1FFu);
        if (ox >= 256) ox -= 512;

        int is_8bpp = (a0 & 0x2000u) != 0;
        uint8_t prio = (uint8_t)((a2 >> 10) & 3u);
        uint32_t base_tile = a2 & 0x03FFu;
        uint32_t pal_bank = (a2 >> 12) & 0x0Fu;

        int16_t pa = 256, pb = 0, pc = 0, pd = 256;
        if (is_affine) {
            uint32_t p = ((a1 >> 9) & 31u) * 32u;
            pa = (int16_t)(g_oam[p + 6u]  | ((uint16_t)g_oam[p + 7u] << 8));
            pb = (int16_t)(g_oam[p + 14u] | ((uint16_t)g_oam[p + 15u] << 8));
            pc = (int16_t)(g_oam[p + 22u] | ((uint16_t)g_oam[p + 23u] << 8));
            pd = (int16_t)(g_oam[p + 30u] | ((uint16_t)g_oam[p + 31u] << 8));
        }
        int hflip = !is_affine && ((a1 & 0x1000u) != 0);
        int vflip = !is_affine && ((a1 & 0x2000u) != 0);

        for (int dy = 0; dy < bh; dy++) {
            int sy = oy + dy;
            if (sy < 0 || sy >= GBA_SCREEN_H) continue;
            for (int dx = 0; dx < bw; dx++) {
                int sx = ox + dx;
                if (sx < 0 || sx >= GBA_SCREEN_W) continue;
                uint32_t idx = (uint32_t)sy * GBA_SCREEN_W + (uint32_t)sx;
                if (prio > line_prio[idx]) continue;

                int tx, ty;
                if (is_affine) {
                    int rx = dx - bw / 2;
                    int ry = dy - bh / 2;
                    tx = ((pa * rx + pb * ry) >> 8) + w / 2;
                    ty = ((pc * rx + pd * ry) >> 8) + h / 2;
                    if (tx < 0 || ty < 0 || tx >= w || ty >= h) continue;
                } else {
                    tx = hflip ? (w - 1 - dx) : dx;
                    ty = vflip ? (h - 1 - dy) : dy;
                }

                uint32_t tile_x = (uint32_t)tx >> 3;
                uint32_t tile_y = (uint32_t)ty >> 3;
                uint32_t tile_num;
                if (mapping_1d) {
                    uint32_t stride = (uint32_t)(w >> 3) * (is_8bpp ? 2u : 1u);
                    tile_num = base_tile + tile_y * stride + tile_x * (is_8bpp ? 2u : 1u);
                } else {
                    tile_num = (base_tile & ~1u) + tile_y * 32u + tile_x * (is_8bpp ? 2u : 1u);
                    if (!is_8bpp) tile_num = base_tile + tile_y * 32u + tile_x;
                }

                uint32_t pal_idx = 0u;
                if (is_8bpp) {
                    uint32_t toff = 0x10000u + (tile_num & 0x3FFu) * 32u + ((uint32_t)ty & 7u) * 8u + ((uint32_t)tx & 7u);
                    if (toff < GBA_VRAM_SIZE) pal_idx = g_vram[toff];
                } else {
                    uint32_t toff = 0x10000u + (tile_num & 0x3FFu) * 32u + ((uint32_t)ty & 7u) * 4u + (((uint32_t)tx & 7u) >> 1);
                    if (toff < GBA_VRAM_SIZE) {
                        uint8_t b = g_vram[toff];
                        uint32_t nib = (tx & 1) ? (b >> 4) : (b & 0x0Fu);
                        if (nib) pal_idx = pal_bank * 16u + nib;
                    }
                }
                if (pal_idx != 0u) {
                    line_color[idx] = pal_obj(pal_idx);
                    line_prio[idx] = prio;
                    line_layer[idx] = 4u; /* OBJ */
                }
            }
        }
    }
}

void gba_ppu_render(uint32_t *rgba_out)
{
    uint16_t dispcnt = mmio16(0x00u);
    uint16_t bldcnt  = mmio16(0x50u);
    uint16_t bldy    = mmio16(0x54u) & 0x1Fu;
    if (bldy > 16u) bldy = 16u;

    /* Forced blank -> white screen */
    if (dispcnt & 0x0080u) {
        for (int i = 0; i < GBA_SCREEN_W * GBA_SCREEN_H; i++) rgba_out[i] = 0xFFFFFFFFu;
        return;
    }

    uint16_t color[GBA_SCREEN_W * GBA_SCREEN_H];
    uint8_t  prio[GBA_SCREEN_W * GBA_SCREEN_H];
    uint8_t  layer[GBA_SCREEN_W * GBA_SCREEN_H];
    uint16_t backdrop = pal_bg(0u);
    for (int i = 0; i < GBA_SCREEN_W * GBA_SCREEN_H; i++) {
        color[i] = backdrop;
        prio[i] = 4u;
        layer[i] = 5u; /* BD */
    }

    uint32_t mode = dispcnt & 7u;
    if (mode == 0u) {
        for (int bg = 0; bg < 4; bg++) {
            if (dispcnt & (1u << (8 + bg))) render_regular_bg(bg, color, prio, layer);
        }
    } else if (mode == 1u) {
        if (dispcnt & (1u << 8))  render_regular_bg(0, color, prio, layer);
        if (dispcnt & (1u << 9))  render_regular_bg(1, color, prio, layer);
        if (dispcnt & (1u << 10)) render_affine_bg(2, color, prio, layer);
    } else if (mode == 2u) {
        if (dispcnt & (1u << 10)) render_affine_bg(2, color, prio, layer);
        if (dispcnt & (1u << 11)) render_affine_bg(3, color, prio, layer);
    } else if (mode == 3u) {
        for (int i = 0; i < GBA_SCREEN_W * GBA_SCREEN_H; i++) {
            color[i] = (uint16_t)(g_vram[i * 2] | ((uint16_t)g_vram[i * 2 + 1] << 8));
            prio[i] = 3u; layer[i] = 2u;
        }
    } else if (mode == 4u) {
        uint32_t base = (dispcnt & 0x0010u) ? 0xA000u : 0x0000u;
        for (int i = 0; i < GBA_SCREEN_W * GBA_SCREEN_H; i++) {
            uint8_t p = g_vram[base + (uint32_t)i];
            if (p) { color[i] = pal_bg(p); prio[i] = 3u; layer[i] = 2u; }
        }
    } else if (mode == 5u) {
        uint32_t base = (dispcnt & 0x0010u) ? 0xA000u : 0x0000u;
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 160; x++) {
                uint32_t off = base + (uint32_t)(y * 160 + x) * 2u;
                color[y * GBA_SCREEN_W + x] = (uint16_t)(g_vram[off] | ((uint16_t)g_vram[off + 1u] << 8));
                prio[y * GBA_SCREEN_W + x] = 3u; layer[y * GBA_SCREEN_W + x] = 2u;
            }
        }
    }

    if (dispcnt & 0x1000u) {
        render_sprites(dispcnt, color, prio, layer);
    }

    uint32_t bld_mode = (bldcnt >> 6) & 3u;
    for (int i = 0; i < GBA_SCREEN_W * GBA_SCREEN_H; i++) {
        uint16_t c = color[i];
        if ((bld_mode == 2u || bld_mode == 3u) && (bldcnt & (1u << layer[i]))) {
            uint32_t r = c & 31u;
            uint32_t g = (c >> 5) & 31u;
            uint32_t b = (c >> 10) & 31u;
            if (bld_mode == 2u) { /* brightness increase (fade to white) */
                r += ((31u - r) * bldy) >> 4;
                g += ((31u - g) * bldy) >> 4;
                b += ((31u - b) * bldy) >> 4;
            } else { /* brightness decrease (fade to black) */
                r -= (r * bldy) >> 4;
                g -= (g * bldy) >> 4;
                b -= (b * bldy) >> 4;
            }
            c = (uint16_t)(r | (g << 5) | (b << 10));
        }
        rgba_out[i] = bgr555_to_rgba(c);
    }
}
