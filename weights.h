/* Консольная программа: insnn_cli in.csv out.csv [режим 0..3] [yaw0]
 * in.csv : gx,gy,gz,ax,ay,az  (100 Гц, рад/с и м/с^2, ось z вверх), строка-заголовок допускается
 * out.csv: k,qw,qx,qy,qz,vx,vy,vz,px,py,pz,gain_mode
 * insnn_cli --bench   — замер времени шага и объёма памяти */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "insnn.h"

static double now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }

static int bench(void) {
    insnn_cfg_t c; insnn_default_cfg(&c);
    insnn_t s; float acc[3] = {0.1f, 0.2f, 9.8f}, g[3] = {0.01f, 0.02f, 0.3f};
    insnn_init(&s, &c, acc, 0.0f);
    const int N = 200000; double sum = 0, mx = 0, sum_l = 0; int nl = 0, nn = 0;
    for (int k = 0; k < N; k++) {
        acc[0] = 0.5f * (float)((k * 7) % 13) / 13 - 0.25f;
        double t0 = now_ns(); insnn_step(&s, g, acc); double dt = now_ns() - t0;
        sum += dt; if (dt > mx) mx = dt;
        if (k > 400 && k % NN_POOL == 0) { sum_l += dt; nl++; } else if (k > 400) nn++;
    }
    printf("шагов: %d\nсреднее на шаг: %.2f мкс\nшаг с запуском LSTM (каждый %d-й): %.2f мкс\nшаг без LSTM: %.2f мкс\nмаксимум: %.2f мкс\n",
           N, sum / N / 1e3, NN_POOL, sum_l / nl / 1e3, (sum - sum_l) / (N - nl) / 1e3, mx / 1e3);
    printf("размер состояния insnn_t: %zu байт\nвеса и нормировка: %zu байт\n", sizeof(insnn_t),
           sizeof(W_IH) + sizeof(W_HH) + sizeof(B_G) + sizeof(W_H1) + sizeof(B_H1) + sizeof(W_H2) + sizeof(B_H2) + sizeof(F_MEAN) + sizeof(F_STD));
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "--bench")) return bench();
    if (argc < 3) { fprintf(stderr, "usage: %s in.csv out.csv [mode 0..3] [yaw0]\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "r"), *o = fopen(argv[2], "w");
    if (!f || !o) { perror("open"); return 1; }
    insnn_cfg_t c; insnn_default_cfg(&c);
    if (argc > 3) c.mode = atoi(argv[3]);
    float yaw0 = argc > 4 ? (float)atof(argv[4]) : 0.0f;
    char line[512]; insnn_t s; int started = 0; float g[3], a[3];
    fprintf(o, "k,qw,qx,qy,qz,vx,vy,vz,px,py,pz\n");
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "%f,%f,%f,%f,%f,%f", &g[0], &g[1], &g[2], &a[0], &a[1], &a[2]) != 6) continue;
        if (!started) { insnn_init(&s, &c, a, yaw0); started = 1; }
        insnn_step(&s, g, a);
        fprintf(o, "%ld,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g,%.7g\n", s.k - 1, s.q[0], s.q[1], s.q[2], s.q[3],
                s.v[0], s.v[1], s.v[2], s.p[0], s.p[1], s.p[2]);
    }
    fclose(f); fclose(o);
    return 0;
}
