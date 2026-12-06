#include "gba_runtime.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_opengl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_GAMEPADS 8

static SDL_Window      *g_window = NULL;
static SDL_GLContext    g_gl_ctx = NULL;
static GLuint           g_tex    = 0;
static SDL_AudioStream *g_audio  = NULL;
static int              g_audio_rate = 0;
static SDL_Gamepad     *g_gamepads[MAX_GAMEPADS];
static int              g_gamepad_count = 0;

static uint32_t      g_fb[GBA_SCREEN_W * GBA_SCREEN_H];
static int16_t       g_audio_buf[2048 * 2];
static int           g_quit   = 0;
static int           g_headless_max = 0;
static int           g_frame_count  = 0;
static int64_t       g_audio_nonzero_samples = 0;
static const char   *g_screenshot_path = NULL;
static FILE         *g_audio_dump = NULL;
static uint64_t      g_last_ticks = 0;

static void write_ppm(const char *path, const uint32_t *rgba)
{
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", GBA_SCREEN_W, GBA_SCREEN_H);
    for (int i = 0; i < GBA_SCREEN_W * GBA_SCREEN_H; i++) {
        uint8_t rgb[3] = {
            (uint8_t)(rgba[i] & 0xFFu),
            (uint8_t)((rgba[i] >> 8) & 0xFFu),
            (uint8_t)((rgba[i] >> 16) & 0xFFu),
        };
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
}

static void open_gamepad(SDL_JoystickID id)
{
    for (int i = 0; i < g_gamepad_count; i++)
        if (SDL_GetGamepadID(g_gamepads[i]) == id) return;
    if (g_gamepad_count >= MAX_GAMEPADS) return;
    SDL_Gamepad *gp = SDL_OpenGamepad(id);
    if (gp) {
        g_gamepads[g_gamepad_count++] = gp;
        fprintf(stdout, "[native-port] Gamepad connected: %s\n", SDL_GetGamepadName(gp));
    }
}

static void close_gamepad(SDL_JoystickID id)
{
    for (int i = 0; i < g_gamepad_count; i++) {
        if (SDL_GetGamepadID(g_gamepads[i]) == id) {
            SDL_CloseGamepad(g_gamepads[i]);
            g_gamepads[i] = g_gamepads[--g_gamepad_count];
            return;
        }
    }
}

static void init_gamepads(void)
{
    int count = 0;
    SDL_JoystickID *ids = SDL_GetGamepads(&count);
    if (ids) {
        for (int i = 0; i < count; i++) open_gamepad(ids[i]);
        SDL_free(ids);
    }
}

static void ensure_audio_stream(int rate)
{
    if (g_audio && g_audio_rate == rate) return;
    if (g_audio) { SDL_DestroyAudioStream(g_audio); g_audio = NULL; }
    SDL_AudioSpec spec = { SDL_AUDIO_S16, 2, rate };
    g_audio = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, NULL, NULL);
    if (g_audio) { g_audio_rate = rate; SDL_ResumeAudioStreamDevice(g_audio); }
}

static void poll_input(void)
{
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
        if (ev.type == SDL_EVENT_QUIT) g_quit = 1;
        else if (ev.type == SDL_EVENT_KEY_DOWN && ev.key.scancode == SDL_SCANCODE_ESCAPE) g_quit = 1;
        else if (ev.type == SDL_EVENT_GAMEPAD_ADDED)   open_gamepad(ev.gdevice.which);
        else if (ev.type == SDL_EVENT_GAMEPAD_REMOVED) close_gamepad(ev.gdevice.which);
    }

    uint16_t mask = 0x03FFu;
    const bool *keys = SDL_GetKeyboardState(NULL);
    if (keys[SDL_SCANCODE_Z] || keys[SDL_SCANCODE_J]) mask &= ~(1u << 0);
    if (keys[SDL_SCANCODE_X] || keys[SDL_SCANCODE_K]) mask &= ~(1u << 1);
    if (keys[SDL_SCANCODE_BACKSPACE] || keys[SDL_SCANCODE_TAB]) mask &= ~(1u << 2);
    if (keys[SDL_SCANCODE_RETURN]) mask &= ~(1u << 3);
    if (keys[SDL_SCANCODE_RIGHT] || keys[SDL_SCANCODE_D]) mask &= ~(1u << 4);
    if (keys[SDL_SCANCODE_LEFT]  || keys[SDL_SCANCODE_A]) mask &= ~(1u << 5);
    if (keys[SDL_SCANCODE_UP]    || keys[SDL_SCANCODE_W]) mask &= ~(1u << 6);
    if (keys[SDL_SCANCODE_DOWN]  || keys[SDL_SCANCODE_S]) mask &= ~(1u << 7);
    if (keys[SDL_SCANCODE_E] || keys[SDL_SCANCODE_RSHIFT]) mask &= ~(1u << 8);
    if (keys[SDL_SCANCODE_Q] || keys[SDL_SCANCODE_LSHIFT]) mask &= ~(1u << 9);

    for (int i = 0; i < g_gamepad_count; i++) {
        SDL_Gamepad *gp = g_gamepads[i];
        if (!gp) continue;
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_SOUTH))          mask &= ~(1u << 0);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_EAST)
         || SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_WEST))           mask &= ~(1u << 1);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_BACK))           mask &= ~(1u << 2);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_START))          mask &= ~(1u << 3);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_DPAD_RIGHT))     mask &= ~(1u << 4);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_DPAD_LEFT))      mask &= ~(1u << 5);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_DPAD_UP))        mask &= ~(1u << 6);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_DPAD_DOWN))      mask &= ~(1u << 7);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER)) mask &= ~(1u << 8);
        if (SDL_GetGamepadButton(gp, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER))  mask &= ~(1u << 9);
        int16_t lx = SDL_GetGamepadAxis(gp, SDL_GAMEPAD_AXIS_LEFTX);
        int16_t ly = SDL_GetGamepadAxis(gp, SDL_GAMEPAD_AXIS_LEFTY);
        if (lx >  10000) mask &= ~(1u << 4);
        if (lx < -10000) mask &= ~(1u << 5);
        if (ly < -10000) mask &= ~(1u << 6);
        if (ly >  10000) mask &= ~(1u << 7);
        if (SDL_GetGamepadAxis(gp, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > 8000) mask &= ~(1u << 8);
        if (SDL_GetGamepadAxis(gp, SDL_GAMEPAD_AXIS_LEFT_TRIGGER)  > 8000) mask &= ~(1u << 9);
    }
    gba_set_keyinput(mask);
}

static void gl_present(void)
{
    int win_w = GBA_SCREEN_W * 4, win_h = GBA_SCREEN_H * 4;
    SDL_GetWindowSizeInPixels(g_window, &win_w, &win_h);
    glViewport(0, 0, win_w, win_h);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glBindTexture(GL_TEXTURE_2D, g_tex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GBA_SCREEN_W, GBA_SCREEN_H,
                    GL_RGBA, GL_UNSIGNED_BYTE, g_fb);

    float target_aspect = (float)GBA_SCREEN_W / (float)GBA_SCREEN_H;
    float win_aspect = (win_h > 0) ? ((float)win_w / (float)win_h) : target_aspect;
    float sx = 1.0f, sy = 1.0f;
    if (win_aspect > target_aspect) sx = target_aspect / win_aspect;
    else                            sy = win_aspect / target_aspect;

    glEnable(GL_TEXTURE_2D);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 1.0f); glVertex2f(-sx, -sy);
    glTexCoord2f(1.0f, 1.0f); glVertex2f( sx, -sy);
    glTexCoord2f(1.0f, 0.0f); glVertex2f( sx,  sy);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(-sx,  sy);
    glEnd();
    glDisable(GL_TEXTURE_2D);
    SDL_GL_SwapWindow(g_window);
}

int platform_should_quit(void) { return g_quit; }

void platform_on_vblank(void)
{
    gba_ppu_render(g_fb);
    int audio_frames = gba_audio_get_frame(g_audio_buf, 2048);
    g_frame_count++;

    if (g_headless_max > 0) {
        for (int i = 0; i < audio_frames * 2; i++)
            if (g_audio_buf[i] != 0) g_audio_nonzero_samples++;
        if (g_audio_dump && audio_frames > 0)
            fwrite(g_audio_buf, sizeof(int16_t), (size_t)audio_frames * 2u, g_audio_dump);
        if (g_frame_count >= g_headless_max) {
            if (g_screenshot_path) write_ppm(g_screenshot_path, g_fb);
            int non_black = 0;
            uint32_t hash = 2166136261u;
            for (int i = 0; i < GBA_SCREEN_W * GBA_SCREEN_H; i++) {
                uint32_t px = g_fb[i] & 0x00FFFFFFu;
                if (px != 0u) non_black++;
                hash = (hash ^ px) * 16777619u;
            }
            fprintf(stdout,
                    "[native-port] Headless OK: %d frames, DISPCNT=0x%04X, non_black=%d/%d, fb_hash=0x%08X, audio_rate=%dHz, audio_nonzero=%lld\n",
                    g_frame_count, gba_r16(0x04000000u), non_black, GBA_SCREEN_W * GBA_SCREEN_H,
                    hash, gba_audio_sample_rate(), (long long)g_audio_nonzero_samples);
            g_quit = 1;
        }
        return;
    }

    if (audio_frames > 0) {
        int rate = gba_audio_sample_rate();
        ensure_audio_stream(rate);
        if (g_audio && SDL_GetAudioStreamQueued(g_audio) < rate * 4 / 10) {
            SDL_PutAudioStreamData(g_audio, g_audio_buf, audio_frames * 2 * (int)sizeof(int16_t));
        }
    }

    poll_input();
    gl_present();

    uint64_t now = SDL_GetTicksNS();
    uint64_t target_ns = 16666667ULL;
    if (g_last_ticks != 0 && now - g_last_ticks < target_ns) {
        SDL_DelayNS(target_ns - (now - g_last_ticks));
    }
    g_last_ticks = SDL_GetTicksNS();
}

int main(int argc, char **argv)
{
    const char *rom_path = "baserom.gba";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--rom") == 0 && i + 1 < argc) rom_path = argv[++i];
        else if (strcmp(argv[i], "--headless-frames") == 0 && i + 1 < argc) g_headless_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--screenshot") == 0 && i + 1 < argc) g_screenshot_path = argv[++i];
        else if (strcmp(argv[i], "--dump-audio") == 0 && i + 1 < argc) g_audio_dump = fopen(argv[++i], "wb");
    }

    if (gba_runtime_init(rom_path) != 0) return 1;

    if (g_headless_max == 0) {
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO | SDL_INIT_GAMEPAD)) {
            gba_runtime_shutdown();
            return 1;
        }
        init_gamepads();
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        g_window = SDL_CreateWindow(GBA_PORT_TITLE, GBA_SCREEN_W * 4, GBA_SCREEN_H * 4,
                                    SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
        if (!g_window) { SDL_Quit(); gba_runtime_shutdown(); return 1; }
        g_gl_ctx = SDL_GL_CreateContext(g_window);
        if (!g_gl_ctx) { SDL_DestroyWindow(g_window); SDL_Quit(); gba_runtime_shutdown(); return 1; }
        SDL_GL_SetSwapInterval(1);

        glGenTextures(1, &g_tex);
        glBindTexture(GL_TEXTURE_2D, g_tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, GBA_SCREEN_W, GBA_SCREEN_H, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, g_fb);
    }

    GBA_PORT_ENTRY_FN(0, 0, 0, 0);

    if (g_headless_max == 0) {
        for (int i = 0; i < g_gamepad_count; i++) SDL_CloseGamepad(g_gamepads[i]);
        if (g_audio) SDL_DestroyAudioStream(g_audio);
        if (g_tex) glDeleteTextures(1, &g_tex);
        if (g_gl_ctx) SDL_GL_DestroyContext(g_gl_ctx);
        if (g_window) SDL_DestroyWindow(g_window);
        SDL_Quit();
    }
    if (g_audio_dump) fclose(g_audio_dump);
    gba_runtime_shutdown();
    return 0;
}
