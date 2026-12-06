# Native PC Port Template (SDL3 + OpenGL)

Compiles the decompiled/lifted GBA C code **natively for the host CPU** (no CPU emulation), replacing only the GBA hardware/BIOS boundary:

- `gba_runtime.c`: Fixed-address GBA memory regions (`mmap`), `gba_r8/16/32` & `gba_w8/16/32`, DMA0–3, GBA BIOS SWIs, 6/14-bit EEPROM saves (`save.sav`), and DirectSound DMA1/DMA2 audio extraction with advancing internal cursors.
- `gba_ppu.c`: Software GBA PPU (Modes 0–4, tiled/bitmap BGs, 4bpp/8bpp 1D/2D OAM sprites, blending).
- `platform_sdl3_gl.c`: SDL3 + OpenGL display, keyboard + XInput/gamepad hotplug, SDL3 audio stream, and headless verification (`--headless-frames`, `--screenshot`, `--dump-audio`).
- `tools/gen_port.py`: Generates `port/gen/` and `port/gen/port_config.h` from `build/lift_equiv/` and `config/compiler.json`, then runs `check_signatures.py`.

## Configuration (`config/compiler.json`)

Add a `"port"` block to `config/compiler.json`:

```json
"port": {
  "title": "My GBA Game (Native Port)",
  "entry": "0x08000180",
  "irq_table": "0x03007FFC",
  "crt0_copies": [
    {"rom": "0x087C2520", "dst": "0x03000000", "size": "0x1010"}
  ]
}
```

## Build & Run

```sh
python3 port/tools/gen_port.py
cmake -S port -B build/native -G Ninja
ninja -C build/native
./build/native/gba_native --rom baserom.gba
```
