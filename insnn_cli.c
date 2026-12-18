#include <math.h>
#include <string.h>
#include "insnn.h"

#define G0 9.80665f

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

static void rot_from_q(const float q[4], float R[9]) {
    float w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - z * w);     R[2] = 2 * (x * z + y * w);
    R[3] = 2 * (x * y + z * w);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - x * w);
    R[6] = 2 * (x * z - y * w);     R[7] = 2 * (y * z + x * w);     R[8] = 1 - 2 * (x * x + y * y);
}

void insnn_default_cfg(insnn_cfg_t *c) { c->kp = 0.5f; c->ki = 0.01f; c->sigma = 1.0f; c->mode = INSNN_COMP_LSTM | INSNN_GATE; }

float insnn_yaw(const insnn_t *s) { return atan2f(s->R[3], s->R[0]); }

void insnn_init(insnn_t *s, const insnn_cfg_t *c, const float acc0[3], float yaw0) {
    memset(s, 0, sizeof *s);
    s->cfg = *c;
    float n = sqrtf(acc0[0] * acc0[0] + acc0[1] * acc0[1] + acc0[2] * acc0[2]);
    if (n < 1e-6f) n = 1.0f;
    float ax = acc0[0] / n, ay = acc0[1] / n, az = acc0[2] / n;
    float roll = atan2f(ay, az), pitch = atan2f(-ax, hypotf(ay, az));
    float cy = cosf(yaw0 / 2), sy = sinf(yaw0 / 2), cp = cosf(pitch / 2), sp = sinf(pitch / 2),
          cr = cosf(roll / 2), sr = sinf(roll / 2);            /* ZYX */
    s->q[0] = cy * cp * cr + sy * sp * sr;
    s->q[1] = cy * cp * sr - sy * sp * cr;
    s->q[2] = cy * sp * cr + sy * cp * sr;
    s->q[3] = sy * cp * cr - cy * sp * sr;
    rot_from_q(s->q, s->R);
}

void insnn_set_position(insnn_t *s, const float p[3], float yaw_offset) {
    memcpy(s->p, p, 3 * sizeof(float));
    s->yaw_offset = yaw_offset;
}

/* Mahony: один шаг. kp/ki уже с учётом «предохранителя». */
static void mahony(insnn_t *s, const float g[3], const float a[3], float kp, float ki) {
    const float dt = 1.0f / INSNN_FS;
    float q0 = s->q[0], q1 = s->q[1], q2 = s->q[2], q3 = s->q[3];
    float n = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), ex = 0, ey = 0, ez = 0;
    if (n > 1e-6f) {
        float ax = a[0] / n, ay = a[1] / n, az = a[2] / n;
        float vx = 2 * (q1 * q3 - q0 * q2), vy = 2 * (q0 * q1 + q2 * q3), vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
        ex = ay * vz - az * vy; ey = az * vx - ax * vz; ez = ax * vy - ay * vx;
    }
    s->bias[0] += ki * ex * dt; s->bias[1] += ki * ey * dt; s->bias[2] += ki * ez * dt;
    for (int i = 0; i < 3; i++) s->bias[i] = fminf(0.5f, fmaxf(-0.5f, s->bias[i]));
    float gx = g[0] + kp * ex + s->bias[0], gy = g[1] + kp * ey + s->bias[1], gz = g[2] + kp * ez + s->bias[2];
    float h = 0.5f * dt;
    float n0 = q0 + h * (-q1 * gx - q2 * gy - q3 * gz);
    float n1 = q1 + h * (q0 * gx + q2 * gz - q3 * gy);
    float n2 = q2 + h * (q0 * gy - q1 * gz + q3 * gx);
    float n3 = q3 + h * (q0 * gz + q1 * gy - q2 * gx);
    float sc = 1.0f / sqrtf(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3);
    s->q[0] = n0 * sc; s->q[1] = n1 * sc; s->q[2] = n2 * sc; s->q[3] = n3 * sc;
}

/* 15 признаков: a_g, w_g (без курса), a_b, w_b, g_b */
static void features(const insnn_t *s, const float g[3], const float a[3], float f[NN_IN]) {
    const float *R = s->R;
    float yaw = atan2f(R[3], R[0]), c = cosf(yaw), sn = sinf(yaw);
    /* R_gb = Rz(-yaw) * R_wb */
    float M[9];
    for (int j = 0; j < 3; j++) {
        M[j] = c * R[j] + sn * R[3 + j];
        M[3 + j] = -sn * R[j] + c * R[3 + j];
        M[6 + j] = R[6 + j];
    }
    for (int i = 0; i < 3; i++) {
        f[i] = M[3 * i] * a[0] + M[3 * i + 1] * a[1] + M[3 * i + 2] * a[2];
        f[3 + i] = M[3 * i] * g[0] + M[3 * i + 1] * g[1] + M[3 * i + 2] * g[2];
        f[6 + i] = a[i];
        f[9 + i] = g[i];
        f[12 + i] = R[6 + i];
    }
}

/* LSTM (1 слой) по NN_STEPS усреднённым шагам + голова -> скорость */
static void lstm_velocity(const insnn_t *s, float out[3]) {
    float h[NN_HID] = {0}, c[NN_HID] = {0}, gate[4 * NN_HID];
    for (int t = 0; t < NN_STEPS; t++) {
        const float *x = s->pool[(s->pool_head + t) % NN_STEPS];
        for (int r = 0; r < 4 * NN_HID; r++) {
            float acc = B_G[r];
            for (int i = 0; i < NN_IN; i++) acc += W_IH[r][i] * x[i];
            for (int i = 0; i < NN_HID; i++) acc += W_HH[r][i] * h[i];
            gate[r] = acc;
        }
        for (int j = 0; j < NN_HID; j++) {
            float ig = sigm(gate[j]), fg = sigm(gate[NN_HID + j]), gg = tanhf(gate[2 * NN_HID + j]),
                  og = sigm(gate[3 * NN_HID + j]);
            c[j] = fg * c[j] + ig * gg;
            h[j] = og * tanhf(c[j]);
        }
    }
    float z[NN_HEAD];
    for (int r = 0; r < NN_HEAD; r++) {
        float acc = B_H1[r];
        for (int i = 0; i < NN_HID; i++) acc += W_H1[r][i] * h[i];
        z[r] = acc > 0 ? acc : 0;
    }
    for (int r = 0; r < 3; r++) {
        float acc = B_H2[r];
        for (int i = 0; i < NN_HEAD; i++) acc += W_H2[r][i] * z[i];
        out[r] = acc;
    }
}

void insnn_step(insnn_t *s, const float gyro[3], const float acc[3]) {
    const float *R = s->R;
    /* 1. R*a (мир) в кольцо */
    float *slot = s->fw[s->fw_head];
    for (int i = 0; i < 3; i++) slot[i] = R[3 * i] * acc[0] + R[3 * i + 1] * acc[1] + R[3 * i + 2] * acc[2];
    s->fw_head = (s->fw_head + 1) % INSNN_TAU_STEPS;
    if (s->fw_n < INSNN_TAU_STEPS) s->fw_n++;

    /* 2. акселерометр, очищенный от ускорения дрона */
    float meas[3] = {acc[0], acc[1], acc[2]}, gain = 1.0f;
    if ((s->cfg.mode & INSNN_COMP_LSTM) && s->vw_n == INSNN_TAU_STEPS + 1) {
        float gw[3] = {0, 0, 0};
        for (int j = 0; j < INSNN_TAU_STEPS; j++) for (int i = 0; i < 3; i++) gw[i] += s->fw[j][i];
        const float *vnew = s->vw[(s->vw_head + INSNN_TAU_STEPS) % (INSNN_TAU_STEPS + 1)];
        const float *vold = s->vw[s->vw_head];
        for (int i = 0; i < 3; i++)
            gw[i] = gw[i] / INSNN_TAU_STEPS - (vnew[i] - vold[i]) / (INSNN_TAU_STEPS / (float)INSNN_FS);
        for (int i = 0; i < 3; i++) meas[i] = R[i] * gw[0] + R[3 + i] * gw[1] + R[6 + i] * gw[2]; /* R^T*gw */
    }
    if (s->cfg.mode & INSNN_GATE) {
        float n = sqrtf(meas[0] * meas[0] + meas[1] * meas[1] + meas[2] * meas[2]);
        float d = (n - G0) / s->cfg.sigma;
        gain = expf(-d * d);
    }
    /* 3. Махони */
    mahony(s, gyro, meas, s->cfg.kp * gain, s->cfg.ki * gain);
    rot_from_q(s->q, s->R);

    /* 4. признаки -> усреднение блоками по NN_POOL; блок заканчивается на k % NN_POOL == 0 */
    float f[NN_IN];
    features(s, gyro, acc, f);
    for (int i = 0; i < NN_IN; i++) s->pool_acc[i] += (f[i] - F_MEAN[i]) / F_STD[i];
    if (s->k % NN_POOL == 0) {
        if (s->k > 0) {
            float *dst = s->pool[s->pool_head];
            for (int i = 0; i < NN_IN; i++) dst[i] = s->pool_acc[i] / NN_POOL;
            s->pool_head = (s->pool_head + 1) % NN_STEPS;
            if (s->pool_n < NN_STEPS) s->pool_n++;
            if (s->pool_n == NN_STEPS) { lstm_velocity(s, s->v); s->v_valid = 1; }
        }
        memset(s->pool_acc, 0, sizeof s->pool_acc);
    }

    /* 5. скорость, повёрнутая на текущий курс, в кольцо; положение */
    if (s->v_valid) {
        float yaw = atan2f(s->R[3], s->R[0]), c = cosf(yaw), sn = sinf(yaw);
        float *w = s->vw[s->vw_head];
        w[0] = c * s->v[0] - sn * s->v[1]; w[1] = sn * s->v[0] + c * s->v[1]; w[2] = s->v[2];
        s->vw_head = (s->vw_head + 1) % (INSNN_TAU_STEPS + 1);
        if (s->vw_n < INSNN_TAU_STEPS + 1) s->vw_n++;
        float yp = yaw + s->yaw_offset, cp = cosf(yp), sp = sinf(yp);
        const float dt = 1.0f / INSNN_FS;
        s->p[0] += (cp * s->v[0] - sp * s->v[1]) * dt;
        s->p[1] += (sp * s->v[0] + cp * s->v[1]) * dt;
        s->p[2] += s->v[2] * dt;
    }
    s->k++;
}
