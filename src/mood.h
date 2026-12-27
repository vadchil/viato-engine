#ifndef VIATO_MOOD_H
#define VIATO_MOOD_H

#include "features.h"

// Psychological Session Mood States
//   Focused    : mood < 0.85
//   Normal     : 0.85 <= mood <= 1.10
//   Distracted : 1.10 < mood <= 1.35
//   Tilted     : mood > 1.35
#define MOOD_FOCUSED    0
#define MOOD_NORMAL     1
#define MOOD_DISTRACTED 2
#define MOOD_TILTED     3

// Time Pressure Regimes
//   Normal : > 30s (or untimed)
//   Stress : 8s .. 30s
//   Panic  : < 8s
#define TP_NORMAL 0
#define TP_STRESS 1
#define TP_PANIC  2

typedef struct {
    float session_mood;     // baseline session mental state (0.65 .. 1.60)
    float current_mood;     // live in-game mood after blunder/tilt/focus shifts
    float last_eval_cp[2];  // previous eval_cp seen by each side [WHITE, BLACK]
    int   has_prev_eval[2];
    float last_shift;       // most recent mood delta
    int   blunder_streak;   // consecutive sharp drops
} MoodState;

typedef struct {
    float mood_value;
    int   mood_state;       // 0=focused, 1=normal, 2=distracted, 3=tilted
    int   time_pressure;    // 0=normal, 1=stress, 2=panic
    float temp_multiplier;  // applied to root selection temperature
    float sim_multiplier;   // applied to PUCT simulation budget
    float noise_add;        // additional perception jitter under tilt/panic
    int   panic_cap_nodes;  // hard simulation cap during <8s panic
    float mood_shift;       // delta applied on this turn
} MoodMod;

static inline int classify_mood(float m) {
    if (m < 0.85f) return MOOD_FOCUSED;
    if (m <= 1.10f) return MOOD_NORMAL;
    if (m <= 1.35f) return MOOD_DISTRACTED;
    return MOOD_TILTED;
}

static inline const char *mood_state_name(int s) {
    switch (s) {
        case MOOD_FOCUSED:    return "focused";
        case MOOD_NORMAL:     return "normal";
        case MOOD_DISTRACTED: return "distracted";
        default:              return "tilted";
    }
}

static inline int classify_time_pressure(int time_left_ms) {
    if (time_left_ms <= 0 || time_left_ms > 30000) return TP_NORMAL;
    if (time_left_ms >= 8000) return TP_STRESS;
    return TP_PANIC;
}

static inline const char *time_pressure_name(int tp) {
    switch (tp) {
        case TP_STRESS: return "stress";
        case TP_PANIC:  return "panic";
        default:        return "normal";
    }
}

static inline void mood_init(MoodState *ms, float initial_mood) {
    float m = v_clampf(initial_mood > 0.1f ? initial_mood : 1.0f, 0.60f, 1.75f);
    ms->session_mood = m;
    ms->current_mood = m;
    ms->last_eval_cp[0] = 0.0f;
    ms->last_eval_cp[1] = 0.0f;
    ms->has_prev_eval[0] = 0;
    ms->has_prev_eval[1] = 0;
    ms->last_shift = 0.0f;
    ms->blunder_streak = 0;
}

// Update in-game mood from observed position evaluation shift (from side-to-move's perspective)
static float mood_update_from_eval(MoodState *ms, int side, float current_eval_cp) {
    float shift = 0.0f;
    if (ms->has_prev_eval[side]) {
        float delta = current_eval_cp - ms->last_eval_cp[side];
        if (delta <= -135.0f) {
            // Own blunder or severe deterioration -> tilt kicks in!
            ms->blunder_streak++;
            float mag = v_clampf((-delta - 100.0f) / 600.0f, 0.12f, 0.34f);
            shift = mag * (1.0f + 0.25f * (float)(ms->blunder_streak - 1));
        } else if (delta >= 140.0f) {
            // Opponent blundered -> adrenaline / focus sharpens!
            ms->blunder_streak = 0;
            shift = -v_clampf((delta - 100.0f) / 700.0f, 0.08f, 0.24f);
        } else if (delta >= 35.0f) {
            // Position improving -> mood stabilizes slightly
            ms->blunder_streak = 0;
            shift = -0.04f + 0.10f * (ms->session_mood - ms->current_mood);
        } else if (delta <= -55.0f) {
            // Gradual worsening -> slight pressure
            shift = 0.05f;
        } else {
            // Calm position -> gradual mean-reversion toward session mood
            shift = 0.12f * (ms->session_mood - ms->current_mood);
        }
    }
    ms->last_eval_cp[side] = current_eval_cp;
    ms->has_prev_eval[side] = 1;
    ms->current_mood = v_clampf(ms->current_mood + shift, 0.60f, 1.75f);
    ms->last_shift = shift;
    return shift;
}

// Compute effective cognitive modifiers from current mood + clock time pressure
static MoodMod mood_compute_modifiers(
    const MoodState *ms,
    int enable_mood,
    int time_left_ms,
    float elo
) {
    MoodMod mod;
    mod.mood_value = enable_mood ? ms->current_mood : 1.0f;
    mod.mood_state = classify_mood(mod.mood_value);
    mod.time_pressure = classify_time_pressure(time_left_ms);
    mod.mood_shift = ms->last_shift;

    // 1. Mood effect on temperature, search discipline, and evaluation noise (1000..3000 Elo)
    float t_elo = v_clampf((elo - 1000.0f) / 2000.0f, 0.0f, 1.0f);
    // Stronger players / GMs resist tilt better, but still feel pressure
    float tilt_damp = 1.0f - 0.42f * t_elo;

    if (!enable_mood) {
        mod.temp_multiplier = 1.0f;
        mod.sim_multiplier  = 1.0f;
        mod.noise_add       = 0.0f;
    } else if (mod.mood_state == MOOD_FOCUSED) {
        mod.temp_multiplier = 0.68f + 0.15f * ((mod.mood_value - 0.60f) / 0.25f);
        mod.sim_multiplier  = 1.15f;
        mod.noise_add       = 0.0f;
    } else if (mod.mood_state == MOOD_NORMAL) {
        mod.temp_multiplier = 0.92f + 0.18f * ((mod.mood_value - 0.85f) / 0.25f);
        mod.sim_multiplier  = 1.0f;
        mod.noise_add       = 0.0f;
    } else if (mod.mood_state == MOOD_DISTRACTED) {
        mod.temp_multiplier = 1.15f + 0.28f * ((mod.mood_value - 1.10f) / 0.25f);
        mod.sim_multiplier  = 0.82f;
        mod.noise_add       = 0.035f * tilt_damp;
    } else {
        // TILTED (> 1.35): impulsive, higher variance, shallower discipline
        float over = v_clampf((mod.mood_value - 1.35f) / 0.40f, 0.0f, 1.0f);
        mod.temp_multiplier = 1.45f + 0.55f * over;
        mod.sim_multiplier  = 0.62f - 0.15f * over;
        mod.noise_add       = (0.065f + 0.05f * over) * tilt_damp;
    }

    // 2. Time pressure effect (>30s Normal | 8-30s Stress | <8s Panic)
    mod.panic_cap_nodes = 0;
    if (mod.time_pressure == TP_STRESS) {
        mod.sim_multiplier  *= 0.55f;
        mod.temp_multiplier *= 1.20f;
        mod.noise_add       += 0.025f * tilt_damp;
    } else if (mod.time_pressure == TP_PANIC) {
        // <8s Panic: abandon deep calculation, rely on fast pattern recognition!
        mod.sim_multiplier  *= 0.18f;
        mod.temp_multiplier *= 1.45f;
        mod.noise_add       += 0.055f * tilt_damp;
        // Scale panic intuition cap smoothly across 1000..3000 (12 nodes at 1000 -> 60 nodes at 3000 GM)
        mod.panic_cap_nodes = 12 + (int)(48.0f * t_elo);
    }

    return mod;
}

#endif // VIATO_MOOD_H
