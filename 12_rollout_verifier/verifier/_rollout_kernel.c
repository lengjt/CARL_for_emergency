#include <math.h>

static inline double wrap_angle(double rad) {
    return atan2(sin(rad), cos(rad));
}

static inline double clamp_val(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline double max_val(double a, double b) {
    return (a > b) ? a : b;
}

static void bicycle_deriv(
    const double s[8],
    double cmd_steer,
    double cmd_force,
    double mu_x,
    double mu_y,
    const double vp[20],
    double out[8]
) {
    /* vp layout:
     * 0: body_mass_kg, 1: effective_mass_kg, 2: iz_kgm2, 3: lf_m, 4: lr_m, 5: cg_height_m,
     * 6: cornering_front, 7: cornering_rear, 8: brake_bias_front, 9: rolling_res, 10: aero_drag,
     * 11: steer_tau_s, 12: force_tau_s, 13: steer_max_rad, 14: steer_rate_max, 15: force_rate_max,
     * 16: max_brake_n, 17: max_drive_n
     */
    const double psi = s[2];
    const double vx = s[3];
    const double vy = s[4];
    const double r = s[5];
    const double delta = s[6];
    const double force = s[7];

    const double g = 9.81;
    const double body_mass = vp[0];
    const double eff_mass = vp[1];
    const double iz = vp[2];
    const double lf = vp[3];
    const double lr = vp[4];
    const double h_cg = vp[5];
    const double cf = vp[6];
    const double cr = vp[7];
    const double bbias = vp[8];
    const double rres = vp[9];
    const double aero = vp[10];

    const double v_lon = max_val(vx, 0.8);
    const double w_body = body_mass * g;
    const double l_tot = lf + lr;

    const double fzf = clamp_val((w_body * lr - h_cg * force) / l_tot, 0.05 * w_body, 0.95 * w_body);
    const double fzr = w_body - fzf;

    double fxf = (force < 0.0) ? (bbias * force) : 0.0;
    double fxr = (force < 0.0) ? ((1.0 - bbias) * force) : force;

    const double max_fxf = mu_x * fzf;
    const double max_fxr = mu_x * fzr;
    fxf = clamp_val(fxf, -max_fxf, max_fxf);
    fxr = clamp_val(fxr, -max_fxr, max_fxr);

    const double rf = fxf / max_val(max_fxf, 1e-6);
    const double rr = fxr / max_val(max_fxr, 1e-6);
    const double capf = mu_y * fzf * sqrt(max_val(0.0, 1.0 - rf * rf));
    const double capr = mu_y * fzr * sqrt(max_val(0.0, 1.0 - rr * rr));

    const double af = atan2(vy + lf * r, v_lon) - delta;
    const double ar = atan2(vy - lr * r, v_lon);

    const double gate = clamp_val(vx / 0.25, 0.0, 1.0);
    const double fyf = -capf * tanh(cf * af / max_val(capf, 1e-6)) * gate;
    const double fyr = -capr * tanh(cr * ar / max_val(capr, 1e-6)) * gate;

    const double cd = cos(delta);
    const double sd = sin(delta);
    const double fx_tot = fxf * cd - fyf * sd + fxr;
    const double fy_tot = fyf * cd + fxf * sd + fyr;

    const double st_tgt = clamp_val(cmd_steer, -vp[13], vp[13]);
    const double d_delta = clamp_val((st_tgt - delta) / vp[11], -vp[14], vp[14]);

    const double f_tgt = clamp_val(cmd_force, -vp[16], vp[17]);
    const double d_force = clamp_val((f_tgt - force) / vp[12], -vp[15], vp[15]);

    const double drag = rres * eff_mass * g * tanh(vx * 5.0) + aero * vx * fabs(vx);
    double dvx = (fx_tot - drag) / eff_mass + r * vy;
    if (vx <= 0.02 && dvx < 0.0) {
        dvx = 0.0;
    }

    double dvy, dr;
    if (vx <= 0.02) {
        dvy = -5.0 * vy;
        dr = -5.0 * r;
    } else {
        dvy = fy_tot / eff_mass - r * vx;
        dr = (lf * (fyf * cd + fxf * sd) - lr * fyr) / iz;
    }

    const double cp = cos(psi);
    const double sp = sin(psi);
    out[0] = vx * cp - vy * sp;
    out[1] = vx * sp + vy * cp;
    out[2] = r;
    out[3] = dvx;
    out[4] = dvy;
    out[5] = dr;
    out[6] = d_delta;
    out[7] = d_force;
}

void rollout_batch_c(
    int k_count,
    int m_prof,
    int n_ctrl_steps,
    int substeps,
    double substep_dt_s,
    int delay_substeps,
    int lqr_horizon_steps,
    const double* ref_poses,   /* (K, m_prof+1, 3) */
    const double* vel_prof,    /* (K, m_prof) */
    const double* curv_prof,   /* (K, m_prof) */
    const double* init_states, /* (K, 8) */
    double mu_x,
    double mu_y,
    const double* vp,          /* (28,) vehicle + LQR params */
    double* rear_poses_out,    /* (K, n_ctrl_steps+1, 3) */
    double* vx_out,            /* (K, n_ctrl_steps+1) */
    double* vy_rear_out,       /* (K, n_ctrl_steps+1) */
    double* r_out,             /* (K, n_ctrl_steps+1) */
    double* steer_out,         /* (K, n_ctrl_steps+1) */
    double* track_err_out,     /* (K, n_ctrl_steps+1) */
    double* lat_err_out,       /* (K, n_ctrl_steps+1) */
    double* head_err_out       /* (K, n_ctrl_steps+1) */
) {
    /* vp[18..27]:
     * 18: lqr_wheelbase_m, 19: lqr_dt_s, 20: lqr_q_long, 21: lqr_r_long,
     * 22: lqr_q_lat_y, 23: lqr_q_lat_psi, 24: lqr_r_lat, 25: stopping_gain, 26: stopping_vel
     */
    const double eff_mass = vp[1];
    const double lr = vp[4];
    const double rres = vp[9];
    const double aero = vp[10];
    const double steer_max = vp[13];
    const double max_brake = vp[16];
    const double max_drive = vp[17];
    const double wb = vp[18];
    const double dt = vp[19];
    const double q_lon = vp[20];
    const double r_lon = vp[21];
    const double q_lat_y = vp[22];
    const double q_lat_psi = vp[23];
    const double r_lat = vp[24];
    const double stop_gain = vp[25];
    const double stop_vel = vp[26];
    const double g = 9.81;

    const double b_lon = ((double)lqr_horizon_steps) * dt;
    const double gain_lon = (b_lon * q_lon) / (b_lon * b_lon * q_lon + r_lon);
    const int n_out = n_ctrl_steps + 1;
    const int n_ref = m_prof + 1;

    for (int k = 0; k < k_count; ++k) {
        double s[8];
        for (int i = 0; i < 8; ++i) s[i] = init_states[k * 8 + i];

        double ring_steer[64];
        double ring_force[64];
        const int d_len = (delay_substeps > 64) ? 64 : ((delay_substeps < 1) ? 1 : delay_substeps);
        for (int i = 0; i < d_len; ++i) {
            ring_steer[i] = s[6];
            ring_force[i] = 0.0;
        }
        int rptr = 0;

        const double* ref_k = ref_poses + k * n_ref * 3;
        const double* vel_k = vel_prof + k * m_prof;
        const double* curv_k = curv_prof + k * m_prof;

        double* rpose_k = rear_poses_out + k * n_out * 3;
        double* vx_k = vx_out + k * n_out;
        double* vyr_k = vy_rear_out + k * n_out;
        double* ro_k = r_out + k * n_out;
        double* st_k = steer_out + k * n_out;
        double* te_k = track_err_out + k * n_out;
        double* le_k = lat_err_out + k * n_out;
        double* he_k = head_err_out + k * n_out;

        rpose_k[0] = s[0] - lr * cos(s[2]);
        rpose_k[1] = s[1] - lr * sin(s[2]);
        rpose_k[2] = wrap_angle(s[2]);
        vx_k[0] = s[3];
        vyr_k[0] = s[4] - s[5] * lr;
        ro_k[0] = s[5];
        st_k[0] = s[6];
        te_k[0] = 0.0;
        le_k[0] = 0.0;
        he_k[0] = 0.0;

        for (int step = 0; step < n_ctrl_steps; ++step) {
            const double psi = s[2];
            const double rx = s[0] - lr * cos(psi);
            const double ry = s[1] - lr * sin(psi);
            const double rh = wrap_angle(psi);

            const double ref_x = ref_k[step * 3 + 0];
            const double ref_y = ref_k[step * 3 + 1];
            const double ref_h = ref_k[step * 3 + 2];

            const double x_err = rx - ref_x;
            const double y_err = ry - ref_y;
            const double lat_err = -x_err * sin(ref_h) + y_err * cos(ref_h);
            const double head_err = wrap_angle(rh - ref_h);

            const int look_idx = (step + lqr_horizon_steps < m_prof) ? (step + lqr_horizon_steps) : (m_prof - 1);
            const double v_look = max_val(0.0, vel_k[look_idx]);
            const double vx_curr = s[3];
            const double delta_curr = s[6];

            const int should_stop = (v_look <= stop_vel) && (vx_curr <= stop_vel);
            double accel_cmd, steer_rate_cmd;

            if (should_stop) {
                accel_cmd = -stop_gain * (vx_curr - v_look);
                steer_rate_cmd = 0.0;
            } else {
                accel_cmd = gain_lon * (v_look - vx_curr);

                double a00 = 1.0, a01 = 0.0, a02 = 0.0;
                double a10 = 0.0, a11 = 1.0, a12 = 0.0;
                double a20 = 0.0, a21 = 0.0, a22 = 1.0;
                double b0 = 0.0, b1 = 0.0, b2 = 0.0;
                double g0 = 0.0, g1 = 0.0, g2 = 0.0;

                for (int j = 0; j < lqr_horizon_steps; ++j) {
                    const int c_idx = (step + j < m_prof) ? (step + j) : (m_prof - 1);
                    const double vj = max_val(0.0, vx_curr + ((double)j) * dt * accel_cmd);
                    const double kj = curv_k[c_idx];
                    const double v_dt = vj * dt;
                    const double v_dt_wb = v_dt / wb;

                    a00 += v_dt * a10; a01 += v_dt * a11; a02 += v_dt * a12;
                    a10 += v_dt_wb * a20; a11 += v_dt_wb * a21; a12 += v_dt_wb * a22;

                    b0 += v_dt * b1;
                    b1 += v_dt_wb * b2;
                    b2 += dt;

                    g0 += v_dt * g1;
                    g1 += v_dt_wb * g2 - v_dt * kj;
                }

                const double e0 = a00 * lat_err + a01 * head_err + a02 * delta_curr + g0;
                const double e1 = wrap_angle(a10 * lat_err + a11 * head_err + a12 * delta_curr + g1);
                const double e2 = wrap_angle(a20 * lat_err + a21 * head_err + a22 * delta_curr + g2);

                const double denom = b0 * b0 * q_lat_y + b1 * b1 * q_lat_psi + r_lat;
                const double numer = b0 * q_lat_y * e0 + b1 * q_lat_psi * e1 + 0.0 * e2;
                steer_rate_cmd = -numer / denom;
            }

            const double steer_req = clamp_val(delta_curr + steer_rate_cmd * dt, -steer_max, steer_max);
            double drag_comp = 0.0;
            if (fabs(vx_curr) >= 0.05) {
                const double sgn = (vx_curr > 0.0) ? 1.0 : -1.0;
                drag_comp = sgn * (rres * eff_mass * g + aero * vx_curr * vx_curr);
            }
            const double force_req = clamp_val(eff_mass * accel_cmd + drag_comp, -max_brake, max_drive);

            for (int sub = 0; sub < substeps; ++sub) {
                const double app_steer = ring_steer[rptr];
                const double app_force = ring_force[rptr];
                ring_steer[rptr] = steer_req;
                ring_force[rptr] = force_req;
                rptr = (rptr + 1) % d_len;

                double k1[8], mid[8], k2[8];
                bicycle_deriv(s, app_steer, app_force, mu_x, mu_y, vp, k1);
                for (int i = 0; i < 8; ++i) mid[i] = s[i] + 0.5 * substep_dt_s * k1[i];
                if (mid[3] < 0.0) mid[3] = 0.0;

                bicycle_deriv(mid, app_steer, app_force, mu_x, mu_y, vp, k2);
                for (int i = 0; i < 8; ++i) s[i] = s[i] + substep_dt_s * k2[i];
                if (s[3] < 0.0) s[3] = 0.0;
            }

            s[2] = wrap_angle(s[2]);
            const double rx_n = s[0] - lr * cos(s[2]);
            const double ry_n = s[1] - lr * sin(s[2]);

            const int idx_n = step + 1;
            const double rnx = ref_k[idx_n * 3 + 0];
            const double rny = ref_k[idx_n * 3 + 1];
            const double rnh = ref_k[idx_n * 3 + 2];
            const double dx = rx_n - rnx;
            const double dy = ry_n - rny;

            rpose_k[idx_n * 3 + 0] = rx_n;
            rpose_k[idx_n * 3 + 1] = ry_n;
            rpose_k[idx_n * 3 + 2] = s[2];
            vx_k[idx_n] = s[3];
            vyr_k[idx_n] = s[4] - s[5] * lr;
            ro_k[idx_n] = s[5];
            st_k[idx_n] = s[6];
            te_k[idx_n] = hypot(dx, dy);
            le_k[idx_n] = fabs(-dx * sin(rnh) + dy * cos(rnh));
            he_k[idx_n] = fabs(wrap_angle(s[2] - rnh));
        }
    }
}
