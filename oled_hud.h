#ifndef OLED_HUD_H
#define OLED_HUD_H

void oled_init(void);
void oled_draw_hud(const char *sign, int conf_pct, int progress_pct, const char *status);

#endif
