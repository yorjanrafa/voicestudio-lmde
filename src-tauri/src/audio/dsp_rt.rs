use crate::commands::DspParamsDto;
use biquad::{Biquad, Coefficients, DirectForm1, Hertz, Type, Q_BUTTERWORTH_F32};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

const MIN_DB_DENOM: f32 = 1e-6;
const LOOKAHEAD_LIMITER_MAX: usize = 64;

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LiveDspTelemetry {
    pub gr_comp_db: f32,
    pub gr_deesser_db: f32,
    pub gr_expander_db: f32,
    pub gr_limiter_db: f32,
    pub gr_dyneq_db: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EqCurvePointDto {
    pub freq_hz: f64,
    pub gain_db: f64,
}

#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

#[inline]
fn lin_to_db(lin: f32) -> f32 {
    if lin <= MIN_DB_DENOM {
        -120.0
    } else {
        20.0 * lin.log10()
    }
}

#[inline]
fn coeff_coef(sample_rate: f32, f0: f32, q: f32, ty: Type<f32>) -> Coefficients<f32> {
    let clamped_sr = sample_rate.max(8_000.0);
    let nyquist = clamped_sr * 0.48;
    let safe_f0 = f0.clamp(12.0, nyquist);
    let safe_q = q.clamp(0.1, 12.0);
    let fs = Hertz::<f32>::from_hz(clamped_sr).expect("valid sample rate");
    let hz = Hertz::<f32>::from_hz(safe_f0).expect("valid f0");
    Coefficients::<f32>::from_params(ty, fs, hz, safe_q)
        .unwrap_or_else(|_| Coefficients::<f32>::from_params(Type::PeakingEQ(0.0), fs, hz, 0.707).unwrap())
}

#[inline]
fn one_pole_alpha(ms: f32, sample_rate: f32) -> f32 {
    let secs = (ms.max(0.05)) * 0.001;
    (-1.0 / (secs * sample_rate.max(8_000.0))).exp()
}

/// Evaluates complex transfer magnitude `20 * log10(|H(e^{j w})|)` for a `biquad::Coefficients<f32>`.
fn biquad_mag_sq(c: &Coefficients<f32>, freq_hz: f64, sample_rate: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * freq_hz / sample_rate.max(8_000.0);
    let cos_w = w.cos();
    let sin_w = w.sin();
    let cos_2w = (2.0 * w).cos();
    let sin_2w = (2.0 * w).sin();

    let num_re = (c.b0 as f64) + (c.b1 as f64) * cos_w + (c.b2 as f64) * cos_2w;
    let num_im = -(c.b1 as f64) * sin_w - (c.b2 as f64) * sin_2w;
    let den_re = 1.0 + (c.a1 as f64) * cos_w + (c.a2 as f64) * cos_2w;
    let den_im = -(c.a1 as f64) * sin_w - (c.a2 as f64) * sin_2w;

    let num_sq = num_re * num_re + num_im * num_im;
    let den_sq = (den_re * den_re + den_im * den_im).max(1e-24);
    num_sq / den_sq
}

/// Computes an exact 64-point log-spaced magnitude curve (`20 Hz .. 20 kHz`) for UI interactive EQ visualization.
pub fn compute_eq_curve(params: &DspParamsDto, sample_rate: f32) -> Vec<EqCurvePointDto> {
    let sr = sample_rate.max(8_000.0);
    let n_pts = 64usize;
    let f_min = 20.0f64;
    let f_max = 20_000.0f64.min((sr as f64) * 0.49);

    let mut sections: Vec<Coefficients<f32>> = Vec::with_capacity(8);

    if params.hpf_enabled {
        let stages = match params.hpf_slope_db {
            0..=14 => 1,
            15..=29 => 2,
            _ => 3,
        };
        let c = coeff_coef(sr, params.hpf_freq_hz as f32, Q_BUTTERWORTH_F32, Type::HighPass);
        for _ in 0..stages {
            sections.push(c);
        }
    }

    if params.eq_enabled {
        if params.eq_low_shelf_db.abs() > 0.05 {
            sections.push(coeff_coef(
                sr,
                params.eq_low_shelf_hz as f32,
                0.707,
                Type::LowShelf(params.eq_low_shelf_db as f32),
            ));
        }
        if params.eq_mud_cut_db.abs() > 0.05 {
            sections.push(coeff_coef(
                sr,
                params.eq_mud_cut_hz as f32,
                params.eq_mud_cut_q as f32,
                Type::PeakingEQ(params.eq_mud_cut_db as f32),
            ));
        }
        if params.eq_presence_db.abs() > 0.05 {
            sections.push(coeff_coef(
                sr,
                params.eq_presence_hz as f32,
                params.eq_presence_q as f32,
                Type::PeakingEQ(params.eq_presence_db as f32),
            ));
        }
        if params.eq_high_shelf_db.abs() > 0.05 {
            sections.push(coeff_coef(
                sr,
                params.eq_high_shelf_hz as f32,
                0.707,
                Type::HighShelf(params.eq_high_shelf_db as f32),
            ));
        }
    }

    let odd_1pole_cut = if params.hpf_enabled && (params.hpf_slope_db == 18 || params.hpf_slope_db == 6) {
        Some(params.hpf_freq_hz)
    } else {
        None
    };

    let mut out = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let t = (i as f64) / ((n_pts - 1) as f64);
        let freq = f_min * (f_max / f_min).powf(t);
        let mut mag_sq = 1.0f64;
        for c in &sections {
            mag_sq *= biquad_mag_sq(c, freq, sr as f64);
        }
        if let Some(fc) = odd_1pole_cut {
            let r = (freq / fc.max(10.0)).powi(2);
            mag_sq *= r / (1.0 + r);
        }
        let gain_db = (10.0 * mag_sq.max(1e-9).log10()).clamp(-36.0, 24.0);
        out.push(EqCurvePointDto {
            freq_hz: freq,
            gain_db,
        });
    }
    out
}

#[inline]
fn make_df1_pair(c: Coefficients<f32>) -> [DirectForm1<f32>; 2] {
    [DirectForm1::new(c), DirectForm1::new(c)]
}

#[derive(Clone, Copy)]
struct OnePoleHpf {
    prev_in: f32,
    prev_out: f32,
    alpha: f32,
}

impl OnePoleHpf {
    fn new(cutoff_hz: f32, sr: f32) -> Self {
        let rc = 1.0 / (2.0 * PI * cutoff_hz.max(15.0));
        let dt = 1.0 / sr.max(8_000.0);
        Self {
            prev_in: 0.0,
            prev_out: 0.0,
            alpha: rc / (rc + dt),
        }
    }

    #[inline]
    fn set_freq(&mut self, cutoff_hz: f32, sr: f32) {
        let rc = 1.0 / (2.0 * PI * cutoff_hz.max(15.0));
        let dt = 1.0 / sr.max(8_000.0);
        self.alpha = rc / (rc + dt);
    }

    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        let y = self.alpha * (self.prev_out + x - self.prev_in);
        self.prev_in = x;
        self.prev_out = y;
        y
    }

    #[inline]
    fn reset(&mut self) {
        self.prev_in = 0.0;
        self.prev_out = 0.0;
    }
}

pub struct LiveDspProcessor {
    sample_rate: f32,
    params: DspParamsDto,

    // 4-stage All-Pass Phase Rotator
    allpass: [[DirectForm1<f32>; 2]; 4],

    // 1st-order + up to 3x 2nd-order HPF
    hpf_one_pole: [OnePoleHpf; 2],
    hpf_stages: [[DirectForm1<f32>; 2]; 3],
    hpf_biquad_count: usize,
    hpf_use_one_pole: bool,

    // Dynamic De-Plosive sidechain + attenuator
    deplosive_lp: [DirectForm1<f32>; 2],
    deplosive_body_bp: [DirectForm1<f32>; 2],
    deplosive_sub_env: f32,
    deplosive_body_env: f32,

    // Parametric EQ (LowShelf, MudPeak, PresencePeak, HighShelf)
    eq_filters: [[DirectForm1<f32>; 2]; 4],

    // 2-Band Dynamic EQ (Boom ~135 Hz + Box ~350 Hz)
    dyn_boom_bp: [DirectForm1<f32>; 2],
    dyn_box_bp: [DirectForm1<f32>; 2],
    dyn_boom_eq: [DirectForm1<f32>; 2],
    dyn_box_eq: [DirectForm1<f32>; 2],
    dyn_boom_env: f32,
    dyn_box_env: f32,
    dyn_last_boom_db: f32,
    dyn_last_box_db: f32,
    dyn_update_counter: usize,

    // Soft Expander / Gate
    exp_env: f32,
    exp_hold_samples: usize,
    exp_gain: f32,
    exp_noise_floor: f32,

    // Split-Band De-Esser
    deesser_bp: [DirectForm1<f32>; 2],
    deesser_env: f32,

    // Main + Parallel Compressor
    comp_env: f32,
    para_env: f32,

    // Aural Exciter
    exciter_hp: [DirectForm1<f32>; 2],

    // Vocal Rider
    rider_speech_env: f32,
    rider_gain_db: f32,

    // Lookahead Brickwall Limiter (fixed zero-alloc ringbuffer)
    lim_ring: [[f32; 2]; LOOKAHEAD_LIMITER_MAX],
    lim_cursor: usize,
    lim_latency: usize,
    lim_gain: f32,
}

impl LiveDspProcessor {
    pub fn new(sample_rate: u32, params: DspParamsDto) -> Self {
        let sr = (sample_rate as f32).max(8_000.0);
        let dummy = coeff_coef(sr, 1000.0, 0.707, Type::PeakingEQ(0.0));
        let mut proc = Self {
            sample_rate: sr,
            params: params.clone(),
            allpass: [
                make_df1_pair(coeff_coef(sr, 140.0, 0.707, Type::AllPass)),
                make_df1_pair(coeff_coef(sr, 380.0, 0.707, Type::AllPass)),
                make_df1_pair(coeff_coef(sr, 920.0, 0.707, Type::AllPass)),
                make_df1_pair(coeff_coef(sr, 2100.0, 0.707, Type::AllPass)),
            ],
            hpf_one_pole: [OnePoleHpf::new(90.0, sr), OnePoleHpf::new(90.0, sr)],
            hpf_stages: [make_df1_pair(dummy), make_df1_pair(dummy), make_df1_pair(dummy)],
            hpf_biquad_count: 2,
            hpf_use_one_pole: false,
            deplosive_lp: make_df1_pair(coeff_coef(sr, 125.0, 0.707, Type::LowPass)),
            deplosive_body_bp: make_df1_pair(coeff_coef(sr, 520.0, 0.8, Type::BandPass)),
            deplosive_sub_env: 0.0,
            deplosive_body_env: 0.0,
            eq_filters: [
                make_df1_pair(dummy),
                make_df1_pair(dummy),
                make_df1_pair(dummy),
                make_df1_pair(dummy),
            ],
            dyn_boom_bp: make_df1_pair(coeff_coef(sr, 135.0, 1.4, Type::BandPass)),
            dyn_box_bp: make_df1_pair(coeff_coef(sr, 350.0, 1.4, Type::BandPass)),
            dyn_boom_eq: make_df1_pair(dummy),
            dyn_box_eq: make_df1_pair(dummy),
            dyn_boom_env: 0.0,
            dyn_box_env: 0.0,
            dyn_last_boom_db: 0.0,
            dyn_last_box_db: 0.0,
            dyn_update_counter: 0,
            exp_env: 0.0,
            exp_hold_samples: 0,
            exp_gain: 1.0,
            exp_noise_floor: db_to_lin(-52.0),
            deesser_bp: make_df1_pair(coeff_coef(sr, 6750.0, 2.2, Type::BandPass)),
            deesser_env: 0.0,
            comp_env: 0.0,
            para_env: 0.0,
            exciter_hp: make_df1_pair(coeff_coef(sr, 6500.0, 0.707, Type::HighPass)),
            rider_speech_env: 0.0,
            rider_gain_db: 0.0,
            lim_ring: [[0.0; 2]; LOOKAHEAD_LIMITER_MAX],
            lim_cursor: 0,
            lim_latency: ((sr * 0.0012).round() as usize).clamp(8, LOOKAHEAD_LIMITER_MAX - 1),
            lim_gain: 1.0,
        };
        proc.update_params(params);
        proc
    }

    pub fn reset_state(&mut self) {
        for stage in &mut self.allpass {
            stage[0].reset_state();
            stage[1].reset_state();
        }
        self.hpf_one_pole[0].reset();
        self.hpf_one_pole[1].reset();
        for stage in &mut self.hpf_stages {
            stage[0].reset_state();
            stage[1].reset_state();
        }
        for c in 0..2 {
            self.deplosive_lp[c].reset_state();
            self.deplosive_body_bp[c].reset_state();
            self.dyn_boom_bp[c].reset_state();
            self.dyn_box_bp[c].reset_state();
            self.dyn_boom_eq[c].reset_state();
            self.dyn_box_eq[c].reset_state();
            self.deesser_bp[c].reset_state();
            self.exciter_hp[c].reset_state();
        }
        for stage in &mut self.eq_filters {
            stage[0].reset_state();
            stage[1].reset_state();
        }
        self.deplosive_sub_env = 0.0;
        self.deplosive_body_env = 0.0;
        self.dyn_boom_env = 0.0;
        self.dyn_box_env = 0.0;
        self.exp_env = 0.0;
        self.exp_hold_samples = 0;
        self.exp_gain = 1.0;
        self.deesser_env = 0.0;
        self.comp_env = 0.0;
        self.para_env = 0.0;
        self.rider_speech_env = 0.0;
        self.rider_gain_db = 0.0;
        self.lim_ring.fill([0.0; 2]);
        self.lim_cursor = 0;
        self.lim_gain = 1.0;
    }

    pub fn update_params(&mut self, next: DspParamsDto) {
        let sr = self.sample_rate;
        self.hpf_one_pole[0].set_freq(next.hpf_freq_hz as f32, sr);
        self.hpf_one_pole[1].set_freq(next.hpf_freq_hz as f32, sr);
        self.hpf_biquad_count = match next.hpf_slope_db {
            0..=14 => 1,
            15..=29 => 2,
            _ => 3,
        };
        self.hpf_use_one_pole = next.hpf_slope_db == 18 || next.hpf_slope_db == 6;

        let hpf_c = coeff_coef(sr, next.hpf_freq_hz as f32, Q_BUTTERWORTH_F32, Type::HighPass);
        for stage in &mut self.hpf_stages {
            stage[0].update_coefficients(hpf_c);
            stage[1].update_coefficients(hpf_c);
        }

        let depl_c = coeff_coef(sr, next.deplosive_freq_hz as f32, 0.707, Type::LowPass);
        self.deplosive_lp[0].update_coefficients(depl_c);
        self.deplosive_lp[1].update_coefficients(depl_c);

        let eq_coeffs = [
            coeff_coef(
                sr,
                next.eq_low_shelf_hz as f32,
                0.707,
                Type::LowShelf(next.eq_low_shelf_db as f32),
            ),
            coeff_coef(
                sr,
                next.eq_mud_cut_hz as f32,
                next.eq_mud_cut_q as f32,
                Type::PeakingEQ(next.eq_mud_cut_db as f32),
            ),
            coeff_coef(
                sr,
                next.eq_presence_hz as f32,
                next.eq_presence_q as f32,
                Type::PeakingEQ(next.eq_presence_db as f32),
            ),
            coeff_coef(
                sr,
                next.eq_high_shelf_hz as f32,
                0.707,
                Type::HighShelf(next.eq_high_shelf_db as f32),
            ),
        ];
        for (idx, c) in eq_coeffs.into_iter().enumerate() {
            self.eq_filters[idx][0].update_coefficients(c);
            self.eq_filters[idx][1].update_coefficients(c);
        }

        let box_bp_c = coeff_coef(sr, next.dynamic_eq_box_freq_hz as f32, 1.4, Type::BandPass);
        self.dyn_box_bp[0].update_coefficients(box_bp_c);
        self.dyn_box_bp[1].update_coefficients(box_bp_c);

        let deess_lo = next.deesser_low_hz as f32;
        let deess_hi = (next.deesser_high_hz as f32).max(deess_lo + 400.0);
        let center_deess = (deess_lo * deess_hi).sqrt();
        let q_deess = (center_deess / (deess_hi - deess_lo).max(400.0)).clamp(0.6, 5.0);
        let deess_c = coeff_coef(sr, center_deess, q_deess, Type::BandPass);
        self.deesser_bp[0].update_coefficients(deess_c);
        self.deesser_bp[1].update_coefficients(deess_c);

        let exc_c = coeff_coef(sr, next.exciter_freq_hz as f32, 0.707, Type::HighPass);
        self.exciter_hp[0].update_coefficients(exc_c);
        self.exciter_hp[1].update_coefficients(exc_c);

        self.params = next;
    }

    /// Processes a block of stereo-interleaved audio (`len = frames * 2`) strictly in-place with zero heap allocations.
    pub fn process_stereo_block(&mut self, stereo: &mut [f32]) -> LiveDspTelemetry {
        let frames = stereo.len() / 2;
        if frames == 0 {
            return LiveDspTelemetry::default();
        }
        let sr = self.sample_rate;
        let mut max_gr_comp = 0.0f32;
        let mut max_gr_deesser = 0.0f32;
        let mut max_gr_expander = 0.0f32;
        let mut max_gr_limiter = 0.0f32;
        let mut max_gr_dyneq = 0.0f32;

        // Precompute envelope smoothing constants outside sample loop.
        let sub_atk = one_pole_alpha(1.0, sr);
        let sub_rel = one_pole_alpha(28.0, sr);
        let dyn_atk = one_pole_alpha(5.0, sr);
        let dyn_rel = one_pole_alpha(95.0, sr);
        let exp_atk = one_pole_alpha(2.0, sr);
        let exp_rel = one_pole_alpha(140.0, sr);
        let noise_up = one_pole_alpha(600.0, sr);
        let noise_dn = one_pole_alpha(120.0, sr);
        let deess_atk = one_pole_alpha(0.8, sr);
        let deess_rel = one_pole_alpha(38.0, sr);
        let comp_atk = one_pole_alpha(self.params.compressor_attack_ms as f32, sr);
        let comp_rel = one_pole_alpha(self.params.compressor_release_ms as f32, sr);
        let para_atk = one_pole_alpha(1.2, sr);
        let para_rel = one_pole_alpha(75.0, sr);
        let rider_env_a = one_pole_alpha(55.0, sr);
        let rider_gain_up = one_pole_alpha(280.0, sr);
        let rider_gain_dn = one_pole_alpha(140.0, sr);
        let lim_rel = one_pole_alpha(45.0, sr);

        let is_tube_warmth = self.params.warmth_mode.eq_ignore_ascii_case("tube");
        let ceiling_lin = db_to_lin(self.params.true_peak_ceiling_dbtp as f32).clamp(0.1, 0.999);
        let hold_limit = ((sr * 0.064) as usize).max(64);
        let makeup_target_boost =
            db_to_lin(((self.params.target_lufs + 16.0).clamp(-8.0, 8.0)) as f32);

        for f in 0..frames {
            let mut l = stereo[f * 2];
            let mut r = stereo[f * 2 + 1];

            // 1. 4-Stage All-Pass Phase Rotator
            if self.params.phase_rotator_enabled {
                for stage in &mut self.allpass {
                    l = stage[0].run(l);
                    r = stage[1].run(r);
                }
            }

            // 2. High-Pass Filter (12 / 18 / 24 / 36 dB/oct)
            if self.params.hpf_enabled {
                if self.hpf_use_one_pole {
                    l = self.hpf_one_pole[0].run(l);
                    r = self.hpf_one_pole[1].run(r);
                }
                for stage_idx in 0..self.hpf_biquad_count {
                    l = self.hpf_stages[stage_idx][0].run(l);
                    r = self.hpf_stages[stage_idx][1].run(r);
                }
            }

            // 3. Dynamic De-Plosive (only cuts <120Hz when transient exceeds mid speech body)
            if self.params.deplosive_enabled {
                let sub_l = self.deplosive_lp[0].run(l);
                let sub_r = self.deplosive_lp[1].run(r);
                let mid_l = self.deplosive_body_bp[0].run(l);
                let mid_r = self.deplosive_body_bp[1].run(r);
                let sub_pk = sub_l.abs().max(sub_r.abs());
                let mid_pk = mid_l.abs().max(mid_r.abs());

                let a_sub = if sub_pk > self.deplosive_sub_env { sub_atk } else { sub_rel };
                self.deplosive_sub_env = a_sub * self.deplosive_sub_env + (1.0 - a_sub) * sub_pk;
                self.deplosive_body_env = sub_rel * self.deplosive_body_env + (1.0 - sub_rel) * mid_pk;

                let ratio = self.deplosive_sub_env / (self.deplosive_body_env + 1e-4);
                if ratio > 1.35 && self.deplosive_sub_env > 0.015 {
                    let excess = ((ratio - 1.35) / 2.2).clamp(0.0, 1.0);
                    let cut_db = excess * (self.params.deplosive_strength_db as f32).clamp(0.0, 18.0);
                    let keep = db_to_lin(-cut_db);
                    l = (l - sub_l) + sub_l * keep;
                    r = (r - sub_r) + sub_r * keep;
                }
            }

            // 4. Parametric 4-Band Sculpting EQ
            if self.params.eq_enabled {
                for stage in &mut self.eq_filters {
                    l = stage[0].run(l);
                    r = stage[1].run(r);
                }
            }

            // 5. 2-Band Dynamic EQ (Boom 135 Hz + Boxiness 350 Hz)
            if self.params.dynamic_eq_enabled {
                let b_boom = self.dyn_boom_bp[0].run(l).abs().max(self.dyn_boom_bp[1].run(r).abs());
                let b_box = self.dyn_box_bp[0].run(l).abs().max(self.dyn_box_bp[1].run(r).abs());
                let ab = if b_boom > self.dyn_boom_env { dyn_atk } else { dyn_rel };
                let ax = if b_box > self.dyn_box_env { dyn_atk } else { dyn_rel };
                self.dyn_boom_env = ab * self.dyn_boom_env + (1.0 - ab) * b_boom;
                self.dyn_box_env = ax * self.dyn_box_env + (1.0 - ax) * b_box;

                self.dyn_update_counter += 1;
                if self.dyn_update_counter >= 32 {
                    self.dyn_update_counter = 0;
                    let boom_db = (lin_to_db(self.dyn_boom_env) + 26.0).max(0.0);
                    let box_db = (lin_to_db(self.dyn_box_env) + 28.0).max(0.0);
                    let target_boom = -(boom_db * 0.65).min(self.params.dynamic_eq_boom_max_db as f32);
                    let target_box = -(box_db * 0.70).min(self.params.dynamic_eq_box_max_db as f32);
                    if (target_boom - self.dyn_last_boom_db).abs() > 0.12 {
                        self.dyn_last_boom_db = target_boom;
                        let c = coeff_coef(sr, 135.0, 1.35, Type::PeakingEQ(target_boom));
                        self.dyn_boom_eq[0].update_coefficients(c);
                        self.dyn_boom_eq[1].update_coefficients(c);
                    }
                    if (target_box - self.dyn_last_box_db).abs() > 0.12 {
                        self.dyn_last_box_db = target_box;
                        let c = coeff_coef(
                            sr,
                            self.params.dynamic_eq_box_freq_hz as f32,
                            1.35,
                            Type::PeakingEQ(target_box),
                        );
                        self.dyn_box_eq[0].update_coefficients(c);
                        self.dyn_box_eq[1].update_coefficients(c);
                    }
                }
                l = self.dyn_boom_eq[0].run(self.dyn_box_eq[0].run(l));
                r = self.dyn_boom_eq[1].run(self.dyn_box_eq[1].run(r));
                max_gr_dyneq = max_gr_dyneq.max((-self.dyn_last_boom_db).max(-self.dyn_last_box_db));
            }

            // 6. Soft Downward Expander with 64 ms hold hysteresis
            if self.params.gate_enabled {
                let abs_pk = l.abs().max(r.abs());
                let ae = if abs_pk > self.exp_env { exp_atk } else { exp_rel };
                self.exp_env = ae * self.exp_env + (1.0 - ae) * abs_pk;

                let nf_a = if abs_pk < self.exp_noise_floor { noise_dn } else { noise_up };
                self.exp_noise_floor = (nf_a * self.exp_noise_floor + (1.0 - nf_a) * abs_pk)
                    .clamp(db_to_lin(-78.0), db_to_lin(-34.0));

                let thresh_db = if self.params.gate_auto_threshold {
                    (lin_to_db(self.exp_noise_floor) + 8.0).clamp(-56.0, -32.0)
                } else {
                    self.params.gate_threshold_db as f32
                };

                let env_db = lin_to_db(self.exp_env);
                let target_gain = if env_db >= thresh_db {
                    self.exp_hold_samples = hold_limit;
                    1.0
                } else if self.exp_hold_samples > 0 {
                    self.exp_hold_samples -= 1;
                    1.0
                } else {
                    let below = thresh_db - env_db;
                    let ratio = (self.params.gate_ratio as f32).max(1.0);
                    let atten = (below * (1.0 - 1.0 / ratio))
                        .min((self.params.gate_range_db as f32).clamp(0.0, 36.0));
                    db_to_lin(-atten)
                };
                self.exp_gain = exp_rel * self.exp_gain + (1.0 - exp_rel) * target_gain;
                l *= self.exp_gain;
                r *= self.exp_gain;
                max_gr_expander = max_gr_expander.max(-lin_to_db(self.exp_gain).min(0.0));
            }

            // 7. Split-Band Zero-Delay De-Esser
            if self.params.deesser_enabled {
                let sib_l = self.deesser_bp[0].run(l);
                let sib_r = self.deesser_bp[1].run(r);
                let sib_pk = sib_l.abs().max(sib_r.abs());
                let ad = if sib_pk > self.deesser_env { deess_atk } else { deess_rel };
                self.deesser_env = ad * self.deesser_env + (1.0 - ad) * sib_pk;
                let sib_db = lin_to_db(self.deesser_env);
                let thr = self.params.deesser_threshold_db as f32;
                if sib_db > thr {
                    let over = sib_db - thr;
                    let ratio = (self.params.deesser_ratio as f32).max(1.0);
                    let gr_db = (over * (1.0 - 1.0 / ratio))
                        .min((self.params.deesser_max_reduction_db as f32).clamp(0.0, 24.0));
                    let keep = db_to_lin(-gr_db);
                    // Subtract attenuated portion of sibilant bandpass from full spectrum cleanly.
                    let drop_gain = 1.0 - keep;
                    l -= sib_l * drop_gain;
                    r -= sib_r * drop_gain;
                    max_gr_deesser = max_gr_deesser.max(gr_db);
                }
            }

            // 8. Analog Warmth (Tape / Asymmetric Tube Soft Saturation)
            if self.params.warmth_enabled && self.params.warmth_drive > 0.01 {
                let drive = 1.0 + (self.params.warmth_drive as f32).clamp(0.0, 1.0) * 2.4;
                let mix = (self.params.warmth_drive as f32).clamp(0.0, 1.0) * 0.45;
                let norm = drive.tanh().max(0.1);
                let shape = |x: f32| -> f32 {
                    if is_tube_warmth {
                        let biased = (x * drive + 0.09).tanh() - 0.09f32.tanh();
                        biased / norm
                    } else {
                        (x * drive).tanh() / norm
                    }
                };
                l = l * (1.0 - mix) + shape(l) * mix;
                r = r * (1.0 - mix) + shape(r) * mix;
            }

            // 9. Broadcast Compressor + Parallel Punch
            let dry_l = l;
            let dry_r = r;
            let abs_peak = l.abs().max(r.abs());
            if self.params.compressor_enabled {
                let ac = if abs_peak > self.comp_env { comp_atk } else { comp_rel };
                self.comp_env = ac * self.comp_env + (1.0 - ac) * abs_peak;
                let env_db = lin_to_db(self.comp_env);
                let thr = self.params.compressor_threshold_db as f32;
                let ratio = (self.params.compressor_ratio as f32).max(1.0);
                let knee = 4.0f32;
                let over = env_db - thr;
                let gr_db = if over <= -knee * 0.5 {
                    0.0
                } else if over < knee * 0.5 {
                    let x = over + knee * 0.5;
                    (1.0 - 1.0 / ratio) * (x * x) / (2.0 * knee)
                } else {
                    over * (1.0 - 1.0 / ratio)
                };
                let comp_gain = db_to_lin(-gr_db);
                let makeup = db_to_lin((((-thr - 12.0).max(0.0)) * (1.0 - 1.0 / ratio) * 0.55).min(9.0));
                l *= comp_gain * makeup;
                r *= comp_gain * makeup;
                max_gr_comp = max_gr_comp.max(gr_db);
            }

            if self.params.parallel_comp_enabled && self.params.parallel_comp_mix > 0.005 {
                let ap = if abs_peak > self.para_env { para_atk } else { para_rel };
                self.para_env = ap * self.para_env + (1.0 - ap) * abs_peak;
                let env_db = lin_to_db(self.para_env);
                let over = (env_db + 28.0).max(0.0);
                let gr = over * 0.88; // ~8.3:1 smash
                let p_gain = db_to_lin(-gr + 10.0);
                let mix = (self.params.parallel_comp_mix as f32).clamp(0.0, 0.5);
                l = (l + dry_l * p_gain * mix) / (1.0 + mix * 0.5);
                r = (r + dry_r * p_gain * mix) / (1.0 + mix * 0.5);
            }

            // 10. Aural Exciter (Air & Sparkle harmonics above cutoff)
            if self.params.exciter_enabled && self.params.exciter_amount > 0.01 {
                let hl = self.exciter_hp[0].run(l);
                let hr = self.exciter_hp[1].run(r);
                let amt = (self.params.exciter_amount as f32).clamp(0.0, 1.0) * 0.55;
                let h_gen = |v: f32| -> f32 {
                    let driven = v * 3.5;
                    (driven.tanh() + 0.12 * driven * driven.abs()).clamp(-0.6, 0.6)
                };
                l += h_gen(hl) * amt;
                r += h_gen(hr) * amt;
            }

            // 11. VAD-Protected Online Vocal Rider (never pumps silence)
            if self.params.vocal_rider_enabled {
                let pk = l.abs().max(r.abs());
                self.rider_speech_env = rider_env_a * self.rider_speech_env + (1.0 - rider_env_a) * pk;
                let env_db = lin_to_db(self.rider_speech_env);
                let range = (self.params.vocal_rider_range_db as f32).clamp(1.0, 12.0);
                let target_gain_db = if env_db > -40.0 {
                    (-18.0 - env_db).clamp(-range, range * 0.75)
                } else {
                    0.0
                };
                let ar = if target_gain_db < self.rider_gain_db || env_db <= -40.0 {
                    rider_gain_dn
                } else {
                    rider_gain_up
                };
                self.rider_gain_db = ar * self.rider_gain_db + (1.0 - ar) * target_gain_db;
                let r_lin = db_to_lin(self.rider_gain_db);
                l *= r_lin;
                r *= r_lin;
            }

            // Target LUFS preview trim before safety limiter
            if self.params.auto_input_level {
                l *= makeup_target_boost;
                r *= makeup_target_boost;
            }

            // 12. Lookahead True-Peak Brickwall Limiter (fixed zero-alloc ring)
            let delayed = self.lim_ring[self.lim_cursor];
            self.lim_ring[self.lim_cursor] = [l, r];
            self.lim_cursor = (self.lim_cursor + 1) % self.lim_latency;

            let in_pk = l.abs().max(r.abs());
            let desired_gain = if in_pk > ceiling_lin {
                ceiling_lin / in_pk
            } else {
                1.0
            };
            if desired_gain < self.lim_gain {
                // Fast ramp before delayed peak exits lookahead window.
                self.lim_gain = 0.72 * self.lim_gain + 0.28 * desired_gain;
            } else {
                self.lim_gain = lim_rel * self.lim_gain + (1.0 - lim_rel) * desired_gain;
            }
            let out_l = (delayed[0] * self.lim_gain).clamp(-ceiling_lin, ceiling_lin);
            let out_r = (delayed[1] * self.lim_gain).clamp(-ceiling_lin, ceiling_lin);
            max_gr_limiter = max_gr_limiter.max(-lin_to_db(self.lim_gain).min(0.0));

            stereo[f * 2] = out_l;
            stereo[f * 2 + 1] = out_r;
        }

        LiveDspTelemetry {
            gr_comp_db: max_gr_comp,
            gr_deesser_db: max_gr_deesser,
            gr_expander_db: max_gr_expander,
            gr_limiter_db: max_gr_limiter,
            gr_dyneq_db: max_gr_dyneq,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eq_curve_attenuates_sub_bass_when_hpf_enabled() {
        let params = DspParamsDto::default();
        let curve = compute_eq_curve(&params, 48_000.0);
        assert_eq!(curve.len(), 64);
        let low = curve.first().unwrap().gain_db;
        let mid = curve[32].gain_db;
        assert!(low < -12.0, "expected strong HPF rolloff at 20 Hz, got {low}");
        assert!(mid.abs() < 6.0, "expected mid passband near 0 dB, got {mid}");
    }

    #[test]
    fn live_dsp_limits_loud_signal_and_reports_gr() {
        let mut params = DspParamsDto::default();
        params.compressor_enabled = true;
        params.compressor_threshold_db = -20.0;
        params.compressor_ratio = 4.0;
        params.true_peak_ceiling_dbtp = -1.0;

        let mut dsp = LiveDspProcessor::new(48_000, params);
        let mut buf = vec![0.0f32; 2048 * 2];
        for i in 0..2048 {
            let s = (2.0 * PI * 440.0 * (i as f32) / 48_000.0).sin() * 0.9;
            buf[i * 2] = s;
            buf[i * 2 + 1] = s;
        }
        let tel = dsp.process_stereo_block(&mut buf);
        let max_out = buf.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_out <= 0.90, "expected ceiling <= -1 dBTP (~0.891), got {max_out}");
        assert!(tel.gr_comp_db > 1.0, "expected positive comp GR, got {}", tel.gr_comp_db);
        assert!(buf.iter().all(|v| v.is_finite()));
    }
}
