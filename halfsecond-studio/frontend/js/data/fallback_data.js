/**
 * HalfSecond Studio — Offline Fallback Snapshot & Client-Side Simulation Engine
 *
 * Values reflect the exact snapshot in HalfSecond/example/metrics.json and
 * HalfSecond/example/simulated_seeds.json (ALL SIMULATED SCORES ONLY).
 * Used automatically whenever the FastAPI server is not running.
 */

import { mulberry32 } from '../engine3d/math.js';

export const OFFLINE_METRICS = {
  seed: 42,
  cost_per_request: 0.025,
  before: 0.3825,
  all_three_original: 0.7575,
  oracle_optional: 0.69,
  mode: 'SIMULATED SCORES ONLY (offline preview snapshot matching HalfSecond/example/metrics.json).',
  evidence_level: 'SIMULATED',
  thresholds: {
    random: 0.108985,
    largest_loss: 0.153141,
    least_confident: 0.031041,
    loss_x_uncertainty: 0.004788,
    uncertain_damaged: -1.0,
    learned: 0.090233,
  },
  forced: {
    random: { exact_match: 0.478333, fixed: 119, broken: 4, requests: 1200, fields: 1200, mean_extra_ms: 500, fixes_per_1000: 99.17, broken_per_1000: 3.33, replay_rate: 1.0, net_gain_per_1000: 95.83 },
    largest_loss: { exact_match: 0.648333, fixed: 325, broken: 6, requests: 1200, fields: 1200, mean_extra_ms: 500, fixes_per_1000: 270.83, broken_per_1000: 5.0, replay_rate: 1.0, net_gain_per_1000: 265.83 },
    least_confident: { exact_match: 0.578333, fixed: 244, broken: 9, requests: 1200, fields: 1200, mean_extra_ms: 500, fixes_per_1000: 203.33, broken_per_1000: 7.5, replay_rate: 1.0, net_gain_per_1000: 195.83 },
    loss_x_uncertainty: { exact_match: 0.650833, fixed: 330, broken: 8, requests: 1200, fields: 1200, mean_extra_ms: 500, fixes_per_1000: 275.0, broken_per_1000: 6.67, replay_rate: 1.0, net_gain_per_1000: 268.33 },
    uncertain_damaged: { exact_match: 0.62, fixed: 295, broken: 10, requests: 1200, fields: 1200, mean_extra_ms: 500, fixes_per_1000: 245.83, broken_per_1000: 8.33, replay_rate: 1.0, net_gain_per_1000: 237.5 },
    learned: { exact_match: 0.656667, fixed: 338, broken: 9, requests: 1200, fields: 1200, mean_extra_ms: 500, fixes_per_1000: 281.67, broken_per_1000: 7.5, replay_rate: 1.0, net_gain_per_1000: 274.17 },
  },
  optional: {
    random: { exact_match: 0.478333, fixed: 119, broken: 4, requests: 1200, fields: 1200, mean_extra_ms: 500, fixes_per_1000: 99.17, broken_per_1000: 3.33, replay_rate: 1.0, net_gain_per_1000: 95.83 },
    largest_loss: { exact_match: 0.648333, fixed: 325, broken: 6, requests: 994, fields: 1200, mean_extra_ms: 414.17, fixes_per_1000: 270.83, broken_per_1000: 5.0, replay_rate: 0.8283, net_gain_per_1000: 265.83 },
    least_confident: { exact_match: 0.578333, fixed: 244, broken: 9, requests: 1199, fields: 1200, mean_extra_ms: 499.58, fixes_per_1000: 203.33, broken_per_1000: 7.5, replay_rate: 0.9992, net_gain_per_1000: 195.83 },
    loss_x_uncertainty: { exact_match: 0.65, fixed: 329, broken: 8, requests: 1024, fields: 1200, mean_extra_ms: 426.67, fixes_per_1000: 274.17, broken_per_1000: 6.67, replay_rate: 0.8533, net_gain_per_1000: 267.5 },
    uncertain_damaged: { exact_match: 0.62, fixed: 295, broken: 10, requests: 1029, fields: 1200, mean_extra_ms: 428.75, fixes_per_1000: 245.83, broken_per_1000: 8.33, replay_rate: 0.8575, net_gain_per_1000: 237.5 },
    learned: { exact_match: 0.658333, fixed: 338, broken: 7, requests: 877, fields: 1200, mean_extra_ms: 365.42, fixes_per_1000: 281.67, broken_per_1000: 5.83, replay_rate: 0.7308, net_gain_per_1000: 275.83 },
  },
  total_calls: 600,
  total_fields: 1200,
  dual_eligible_calls: 42,
  dual_learned_both_fixed: 31,
  dual_rule_both_fixed: 28,
  dual_learned_rate: 0.7381,
  dual_rule_rate: 0.6667,
  feature_names: [
    'conf_self', 'gap_self', 'entropy_self', 'lost_self', 'center_self', 'unc_x_loss_self',
    'conf_min_nbr', 'gap_min_nbr', 'entropy_min_nbr', 'lost_min_nbr', 'center_min_nbr', 'unc_x_loss_min_nbr',
    'conf_max_nbr', 'gap_max_nbr', 'entropy_max_nbr', 'lost_max_nbr', 'center_max_nbr', 'unc_x_loss_max_nbr',
  ],
  policy_order: ['random', 'largest_loss', 'least_confident', 'loss_x_uncertainty', 'uncertain_damaged', 'learned'],
  policy_labels: {
    no_replay: 'No replay',
    random: 'Random window',
    largest_loss: 'Largest loss',
    least_confident: 'Least confident',
    loss_x_uncertainty: 'Loss × uncertainty',
    uncertain_damaged: 'Uncertain damaged digit',
    learned: 'Learned selector',
    oracle_optional: 'Oracle (with skip)',
    all_three_original: 'Full original (3 windows)',
  },
  policy_colors: {
    no_replay: '#64748b',
    random: '#7c8d94',
    largest_loss: '#38bdf8',
    least_confident: '#a78bfa',
    loss_x_uncertainty: '#f59e0b',
    uncertain_damaged: '#2dd4bf',
    learned: '#8ef4cf',
    oracle_optional: '#e2e8f0',
    all_three_original: '#fb7185',
  },
};

export const OFFLINE_SEEDS = {
  seeds: [
    { seed: 42, random: 0.47833, largest_loss: 0.64833, least_confident: 0.57833, loss_x_uncertainty: 0.65083, uncertain_damaged: 0.62000, learned: 0.65667, diff_vs_best_rule_pp: 0.583 },
    { seed: 43, random: 0.49167, largest_loss: 0.62000, least_confident: 0.55250, loss_x_uncertainty: 0.61583, uncertain_damaged: 0.58583, learned: 0.62500, diff_vs_best_rule_pp: 0.500 },
    { seed: 44, random: 0.47250, largest_loss: 0.64250, least_confident: 0.58917, loss_x_uncertainty: 0.64333, uncertain_damaged: 0.62333, learned: 0.65167, diff_vs_best_rule_pp: 0.833 },
    { seed: 45, random: 0.46917, largest_loss: 0.62750, least_confident: 0.55833, loss_x_uncertainty: 0.62917, uncertain_damaged: 0.60250, learned: 0.63833, diff_vs_best_rule_pp: 0.917 },
    { seed: 46, random: 0.48250, largest_loss: 0.64167, least_confident: 0.57417, loss_x_uncertainty: 0.64083, uncertain_damaged: 0.61667, learned: 0.64333, diff_vs_best_rule_pp: 0.167 },
    { seed: 47, random: 0.45750, largest_loss: 0.61917, least_confident: 0.55000, loss_x_uncertainty: 0.61917, uncertain_damaged: 0.59917, learned: 0.62667, diff_vs_best_rule_pp: 0.750 },
    { seed: 48, random: 0.49167, largest_loss: 0.63333, least_confident: 0.56917, loss_x_uncertainty: 0.63000, uncertain_damaged: 0.60500, learned: 0.64000, diff_vs_best_rule_pp: 0.667 },
    { seed: 49, random: 0.47167, largest_loss: 0.63167, least_confident: 0.57000, loss_x_uncertainty: 0.62917, uncertain_damaged: 0.61167, learned: 0.64000, diff_vs_best_rule_pp: 0.833 },
    { seed: 50, random: 0.46583, largest_loss: 0.61917, least_confident: 0.54583, loss_x_uncertainty: 0.62167, uncertain_damaged: 0.58417, learned: 0.62250, diff_vs_best_rule_pp: 0.083 },
    { seed: 51, random: 0.42083, largest_loss: 0.61000, least_confident: 0.54000, loss_x_uncertainty: 0.60417, uncertain_damaged: 0.58167, learned: 0.62083, diff_vs_best_rule_pp: 1.083 },
  ],
  means: {
    random: 0.47017,
    largest_loss: 0.62933,
    least_confident: 0.56275,
    loss_x_uncertainty: 0.62842,
    uncertain_damaged: 0.60300,
    learned: 0.63650,
  },
  stds: {
    random: 0.02068,
    largest_loss: 0.01246,
    least_confident: 0.01538,
    loss_x_uncertainty: 0.01389,
    uncertain_damaged: 0.01453,
    learned: 0.01238,
  },
  positive_vs_loss_x_unc: 10,
  total_seeds: 10,
  evidence_level: 'SIMULATED',
  interpretation: 'Over 10 simulated seeds, Learned selector averaged 63.65% vs 62.93% for Largest loss (+0.72 pp). Keep simulated numbers off your résumé.',
};

export function generateOfflineCalls(seed = 42, count = 60) {
  const rand = mulberry32(seed);
  const calls = [];
  for (let i = 0; i < count; i++) {
    const makeQ = (fIdx) => {
      const ref = [0, 1, 2].map(() => Math.floor(rand() * 10));
      const sender = ref.map((d) => (rand() < 0.09 ? Math.floor(rand() * 10) : d));
      const lost = [0, 1, 2].map(() => (rand() < 0.52 ? +(0.12 + rand() * 0.72).toFixed(4) : 0));
      const rec = ref.map((d, j) => (lost[j] > 0.25 && rand() < 0.7 ? Math.floor(rand() * 10) : d));
      const before = rec.every((d, j) => d === ref[j]);
      const delta = [0, 1, 2].map((j) => {
        const patched = rec.slice();
        patched[j] = sender[j];
        const ok = patched.every((d, k) => d === ref[k]);
        return (ok ? 1 : 0) - (before ? 1 : 0);
      });
      const predGain = [0, 1, 2].map((j) => (lost[j] > 0 ? +Math.max(0, (delta[j] === 1 ? 0.42 : 0.06) + lost[j] * 0.28 + (rand() - 0.5) * 0.14).toFixed(4) : 0));
      const learned = predGain.indexOf(Math.max(...predGain));
      const ruleScores = lost.map((l, j) => l * (rec[j] === ref[j] ? 0.4 : 0.85));
      const rule = ruleScores.indexOf(Math.max(...ruleScores));
      const flags = [];
      if (learned !== rule) flags.push('differ');
      if (delta[learned] < 1 && delta.includes(1)) flags.push('fail');
      if (delta[learned] === -1) flags.push('harm');
      if (delta[learned] === 1) flags.push('fixed');
      if (predGain[learned] < 0.09) flags.push('skip');
      return {
        row_index: i * 2 + fIdx,
        call_index: i,
        field_index: fIdx,
        field_name: fIdx === 0 ? 'order' : 'gate',
        time_range_label: fIdx === 0 ? '0.0 – 1.5 s' : '1.5 – 3.0 s',
        received: rec,
        reference: ref,
        sender_prediction: sender,
        lost,
        predicted_gain: predGain,
        delta,
        before_correct: before,
        original_all_correct: sender.every((d, j) => d === ref[j]),
        forced_learned: learned,
        optional_learned: predGain[learned] > 0.09 ? learned : -1,
        forced_loss_x_uncertainty: rule,
        oracle_choice: delta.includes(1) ? delta.indexOf(1) : -1,
        oracle_gain: Math.max(0, ...delta),
        learned_outcome: delta[learned],
        rule_outcome: delta[rule],
        flags,
      };
    };
    const order = makeQ(0);
    const gate = makeQ(1);
    calls.push({
      call_index: i,
      order,
      gate,
      dual_fixable: order.delta.includes(1) && gate.delta.includes(1),
      disjoint_repair_required: order.delta.includes(1) && gate.delta.includes(1),
      any_harm_by_learned: order.learned_outcome === -1 || gate.learned_outcome === -1,
      any_miss_by_learned: order.flags.includes('fail') || gate.flags.includes('fail'),
      any_disagree: order.flags.includes('differ') || gate.flags.includes('differ'),
      evidence_level: 'SIMULATED',
    });
  }
  return calls;
}

export const OFFLINE_PRESETS = [
  { id: 'demo-dispatch-01', transcript: 'Send fifteen boxes to gate sixty.', boxes: 15, gate: 60, duration_ms: 3400, default_loss_ms: [[540, 880], [2500, 2860]], description: 'Canonical blueprint pair: both targets suffer burst loss.' },
  { id: 'demo-dispatch-02', transcript: 'Gate twenty two needs fifty seven boxes.', boxes: 57, gate: 22, duration_ms: 3800, default_loss_ms: [[620, 960], [2580, 2940]], description: 'Reversed field order defeating fixed-position shortcuts.' },
  { id: 'demo-dispatch-03', transcript: 'Fifteen boxes please at gate sixteen.', boxes: 15, gate: 16, duration_ms: 3600, default_loss_ms: [[240, 560], [2620, 2980]], description: 'Same-sounding teen/ty pair with filler word.' },
  { id: 'demo-dispatch-05', transcript: 'Bring thirty eight boxes to gate ninety one.', boxes: 38, gate: 91, duration_ms: 4100, default_loss_ms: [], description: 'Clean control turn with zero loss (optimal action = SKIP).' },
];

export const OFFLINE_KNOWLEDGE = {
  overview: {
    title: 'HalfSecond',
    subtitle: 'A voice app can recover just 500 milliseconds of a broken sentence. Which part should it ask for?',
    canonical_utterance: 'Send fifteen boxes to gate sixty.',
    research_question: 'Can a small model learn which missing audio would change a specific answer, and recognize when another listen would make things worse?',
    specific_claim_to_test: 'For one damaged utterance, give the receiver two different questions. Learn the signed change in exact field accuracy for each possible source-window request.',
    boundary_note: 'No exact match appeared in reviewed public sources on Dec 23, 2026. Avoid "world first" claims.',
    shortcut_to_remove: 'Starter benchmark uses fixed field positions and known digit boundaries. Natural speech must randomize order and hide boundaries.',
    canonical_tokens: [
      { text: 'Send', field: null, lost: false },
      { text: 'fifteen', field: 'boxes', lost: true },
      { text: 'boxes', field: null, lost: false },
      { text: 'to', field: null, lost: false },
      { text: 'gate', field: null, lost: false },
      { text: 'sixty', field: 'gate', lost: true },
    ],
  },
  business_problem: {
    headline: 'One wrong word ruins a structured voice order',
    summary: 'An order can fail even when transcript WER is low if one critical quantity or gate is damaged.',
    external_benchmarks: [
      { source: 'VoiceCodeBench', metric: '1,482 structured values in 300 recorded segments', scope: 'Does not measure replay benefit.' },
      { source: 'AssemblyAI', metric: 'Entity errors by category (vendor benchmark)', scope: 'Highlights entity sensitivity.' },
      { source: 'Zhou et al.', metric: '44% mean error rate across 15 models on street names', scope: 'Task-specific; not replay evidence.' },
    ],
    prior_work_matrix: [],
    why_byte_math_matters: '500 ms raw 16 kHz PCM16 = 16,000 B, whereas a full 6 s Opus 16 kb/s turn = 12,000 B before overhead.',
  },
  references: [
    { id: 1, short: 'Greenhouse', group: 'Hiring Signals', cluster: 'hiring', title: 'Talent Matching criteria', detail: 'State method, population, and outcome plainly.' },
    { id: 2, short: 'NACE 2027', group: 'Hiring Signals', cluster: 'hiring', title: 'Student résumé outlook', detail: 'Open with one broken number; credit contributors.' },
    { id: 3, short: 'Quora', group: 'Hiring Signals', cluster: 'hiring', title: 'ML Engineer, New Grad', detail: 'Offline eval, failure analysis, and trade-offs.' },
    { id: 4, short: 'Retell AI', group: 'Hiring Signals', cluster: 'hiring', title: 'SWE, New Grad', detail: 'Working buffer, timeouts, local setup.' },
    { id: 5, short: 'Aircall', group: 'Hiring Signals', cluster: 'hiring', title: 'Evals & Voice Models', detail: 'Senior benchmark design calibration.' },
    { id: 6, short: 'VoiceCodeBench', group: 'User Problem', cluster: 'problem', title: 'Structured value recovery', detail: '1,482 values across 300 segments.' },
    { id: 7, short: 'AssemblyAI', group: 'User Problem', cluster: 'problem', title: 'Entity error rates', detail: 'Vendor entity benchmark.' },
    { id: 8, short: 'Zhou et al.', group: 'User Problem', cluster: 'problem', title: 'Street-name transcription', detail: '44% mean error across 15 models.' },
    { id: 9, short: 'Interspeech', group: 'Prior Work', cluster: 'prior_work', title: 'Frame priority by impact', detail: 'Avoid generic important-audio-first claims.' },
    { id: 10, short: 'Béchet & Favre', group: 'Prior Work', cluster: 'prior_work', title: 'ASR error localization', detail: 'Location != replay fix.' },
    { id: 11, short: 'Dissen et al.', group: 'Prior Work', cluster: 'prior_work', title: 'Packet-loss ASR (2024)', detail: 'Adaptation vs unseen window fetch.' },
    { id: 12, short: 'US9674328B2', group: 'Prior Work', cluster: 'prior_work', title: 'Hybrid client-server ASR', detail: 'Selective client-server processing.' },
    { id: 13, short: 'Echo', group: 'Prior Work', cluster: 'prior_work', title: 'Repeated listening', detail: 'Degraded replay != unseen source.' },
    { id: 14, short: 'FSDD', group: 'Data & Stack', cluster: 'stack', title: 'Free Spoken Digit Dataset', detail: '3,000 clips, 6 speakers, CC BY-SA 4.0.' },
    { id: 15, short: 'Wav2Vec2', group: 'Data & Stack', cluster: 'stack', title: 'wav2vec2-base-960h', detail: 'Frozen 16 kHz English CTC backbone.' },
    { id: 16, short: 'RFC 7587', group: 'Data & Stack', cluster: 'stack', title: 'Opus RTP & FEC', detail: 'Equal-codec byte accounting baseline.' },
    { id: 17, short: 'Whisper Base', group: 'Data & Stack', cluster: 'stack', title: 'whisper-base.en', detail: 'Week 7 transfer check.' },
  ],
  roadmap: [],
  hiring_playbooks: [],
  resume_strategy: { existing_projects: [], linkedin_template: '', resume_template: '', recommendation: '', tie_guidance: '' },
  launch_storyboard: [],
  dataset_cards: [],
  protocol_checklist: [],
  github_above_fold: [],
};
