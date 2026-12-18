/* insnn — БИНС малого БПЛА: фильтр Махони + LSTM-оценка скорости, замкнутый контур.
 * Чистый C99, без malloc и без внешних библиотек (кроме <math.h>), float32.
 * Вызывать insnn_step() с частотой 100 Гц. Ось z вверх, акселерометр при покое ~ +g. */
#ifndef INSNN_H
#define INSNN_H
#include "weights.h"

#define INSNN_FS        100
#define INSNN_COMP_LSTM 1   /* вычитать ускорение дрона, найденное по скорости LSTM */
#define INSNN_GATE      2   /* адаптивный Kp: меньше доверия, если |a| далеко от g */
#define INSNN_TAU_STEPS 50  /* интервал дифференцирования скорости: 0.5 с */

typedef struct {
    float kp, ki;           /* усиления Махони (0.5 и 0.01 по умолчанию) */
    float sigma;            /* ширина «предохранителя», м/с^2 (1.0) */
    int   mode;             /* 0 — обычный Махони (скорость LSTM всё равно считается) */
} insnn_cfg_t;

typedef struct {
    insnn_cfg_t cfg;
    long  k;                                  /* номер отсчёта */
    float q[4], bias[3];                      /* кватернион w,x,y,z и смещение гироскопа */
    float R[9];                               /* матрица поворота тело->мир */
    float pool_acc[NN_IN];                    /* сумма признаков текущего блока */
    float pool[NN_STEPS][NN_IN];              /* кольцо усреднённых признаков */
    int   pool_head, pool_n;
    float v[3];                               /* скорость в осях «по горизонту без курса», м/с */
    int   v_valid;
    float fw[INSNN_TAU_STEPS][3];             /* кольцо R*a (мировая система) */
    float vw[INSNN_TAU_STEPS + 1][3];         /* кольцо скорости, повёрнутой на текущий курс */
    int   fw_head, fw_n, vw_head, vw_n;
    float yaw_offset, p[3];                   /* положение: Rz(yaw+offset)*v интегрируется */
} insnn_t;

void  insnn_default_cfg(insnn_cfg_t *c);
void  insnn_init(insnn_t *s, const insnn_cfg_t *c, const float acc0[3], float yaw0);
void  insnn_step(insnn_t *s, const float gyro[3], const float acc[3]);
void  insnn_set_position(insnn_t *s, const float p[3], float yaw_offset);  /* привязка по ГНСС */
float insnn_yaw(const insnn_t *s);
#endif
